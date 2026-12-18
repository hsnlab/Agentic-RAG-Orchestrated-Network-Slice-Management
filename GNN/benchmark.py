"""
benchmark.py
=============
Benchmark tables for the fused LSTM+GNN: several moment-consistency weights
(lambda) against baselines, all scored on the SAME test windows, nodes and
targets of a dataset. Each dataset (datasets.py) sets its own windows - e.g.
VARIoT: 1500 flows, a 600 s horizon, stride 250 - overlapping windows, split
80/10/10 by flow index with a purge gap so no window shares flows with
another split (see graph_builder.build_windowed_graphs_from_df).

Methods (--methods; METHODS below)
-------
  global-mean      - training-set mean of every target (the R2 = 0 reference)
  historical-mean  - each node's mean target over the training windows,
                     global mean for nodes never seen there
  persistence      - the node's own values in the feature window: "the next
                     horizon looks like the last window". The GNN does not get
                     these as inputs (NODE_FEATURE_COLS_SRC has no packet-length
                     or byte-volume columns), so this is a real test of it.
  ridge, random-forest - the GNN's node features, no graph, no LSTM context
  graphsage        - the GNN without LSTM fusion (train_gnn.GraphSAGEModel)
  fused            - FusedGraphSAGEModel, trained two-stage like train_fused.py
                     (train_gnn.train_two_stage), one row per --weights value
  ahstgnn          - AHSTGNN (arXiv 2303.00498), the authors' network on our
                     windows as time steps (benchmark_models.py)
  netflow-mgae     - the NetFlow masked graph autoencoder (arXiv 2604.20483),
                     re-implemented (benchmark_models.py)

A new model is one function registered in METHODS: it gets the run's
Context (graphs, tabulated nodes, scaler) and returns its log1p predictions
for the nodes with a target and for the served nodes, in tabulate's order.

Metrics (test split, log1p space, after predict_fused.py's clamp to >= 0 -
i.e. what the RAG receives)
-------
  served MAE / R2  - mean over the 7 targets, nodes that have a target
  zero %           - served nodes with at least one field exactly 0
  inconsistent %   - served nodes violating any of C1-C5
                     (train_gnn.consistency_gaps; C6 is the zero % column)
Trained methods: mean +- std over --seeds. Writes, per dataset,
<out-dir>/<dataset>_stride<stride>.json (every run) and .md (Markdown +
LaTeX tables), then <out-dir>/comparison.md over every dataset's .json
there; no model checkpoint.

    python benchmark.py --dataset variot 5g-cgad --weights 0 0.1 1 --seeds 0 1 2
    python benchmark.py --compare-only
"""

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

import benchmark_models
import datasets
import gnn_config
from ablation_consistency import prepare, train_fused_model
from graph_builder import TARGET_COLS, split_window_pairs
from train_gnn import GraphSAGEModel, train_model, get_device, consistency_gaps, regression_mask

OUT_DIR = gnn_config.OUTPUT_DIR / "benchmark"


def window_frames(df, window_size, horizon_seconds, stride=None):
    """(feature_df, target_df) per window for train/val/test - from
    graph_builder.split_window_pairs, i.e. exactly the windows and split
    build_windowed_graphs_from_df builds the GNN's graphs from."""
    pairs, _, splits = split_window_pairs(df, window_size, horizon_seconds=horizon_seconds,
                                          stride=stride)
    return tuple([pairs[k] for k in sel] for sel in splits)


def node_means(frame):
    return frame.groupby("Source IP")[TARGET_COLS].mean()


def tabulate(graphs, frames, ip_to_idx, scaler):
    """Per split: node features, past-window values and log1p targets of
    the served nodes (train_mask) and of the nodes with a target
    (reg_mask). Checks each window's targets against the graph's y, so a
    misaligned window can't silently score the baselines on other nodes."""
    idx_to_ip = {i: ip for ip, i in ip_to_idx.items()}
    out = defaultdict(list)
    for g, (feat, tgt) in zip(graphs, frames, strict=True):
        served = np.flatnonzero(g.train_mask.numpy())
        reg = np.flatnonzero(regression_mask(g).numpy())
        past = node_means(feat)
        y_reg = g.y[reg].double().numpy() * scaler.scale_ + scaler.mean_
        if not np.allclose(node_means(tgt).loc[[idx_to_ip[i] for i in reg]].values, y_reg, atol=1e-3):
            raise RuntimeError("baseline windows don't match the graph windows")
        out["served_ips"] += [idx_to_ip[i] for i in served]
        out["x_served"].append(g.x[served].numpy())
        out["x_reg"].append(g.x[reg].numpy())
        out["past_served"].append(past.loc[[idx_to_ip[i] for i in served]].values)
        out["past_reg"].append(past.loc[[idx_to_ip[i] for i in reg]].values)
        out["reg_ips"] += [idx_to_ip[i] for i in reg]
        out["y_reg"].append(y_reg)
    return {k: (np.concatenate(v) if k not in ("served_ips", "reg_ips") else v) for k, v in out.items()}


def score(pred_reg, y_reg, pred_served, scaler):
    p = np.maximum(pred_reg, 0)          # predict_fused.py's clamp (real >= 0)
    served = np.maximum(pred_served, 0)
    mae = np.abs(p - y_reg).mean(0)
    r2 = 1 - ((y_reg - p) ** 2).sum(0) / ((y_reg - y_reg.mean(0)) ** 2).sum(0)
    gaps = consistency_gaps(torch.from_numpy((served - scaler.mean_) / scaler.scale_), scaler).numpy()
    return {
        "mae": float(mae.mean()), "r2": float(r2.mean()),
        "mae_per_target": dict(zip(TARGET_COLS, map(float, mae))),
        "zero_pct": float(100 * (served <= 0).any(1).mean()),
        "inconsistent_pct": float(100 * (gaps[:, :6] > 1e-3).any(1).mean()),
    }


def train_graphsage(train_g, val_g, scaler, seed, patience, device, epochs=10000):
    """The GNN without LSTM fusion or slice head, otherwise the fused
    model's hyperparameters (train_fused.py's CLI defaults)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = GraphSAGEModel(train_g[0].num_node_features, 128, train_g[0].y.shape[1],
                           num_layers=3, dropout=0.3, use_batchnorm=True)
    return train_model(model, train_g, val_g, scaler, epochs=epochs, lr=0.0015,
                       weight_decay=0.0001, patience=patience, grad_clip=0.5,
                       batch_size=16, device=device)


@torch.no_grad()
def gnn_predictions(model, graphs, scaler, device, fused):
    """log1p predictions for reg nodes and served nodes (same node order as
    tabulate), plus slice accuracy for the fused model."""
    model.eval()
    reg, served, correct, labeled = [], [], 0, 0
    for d in graphs:
        d = d.to(device)
        if fused:
            out, logits = model(d.x, d.edge_index, d.context, batch=None)
            if bool(d.slice_mask.any()):
                correct += int((logits[d.slice_mask].argmax(1) == d.y_slice[d.slice_mask]).sum())
                labeled += int(d.slice_mask.sum())
        else:
            out = model(d.x, d.edge_index)
        reg.append(out[regression_mask(d)])
        served.append(out[d.train_mask])

    def to_log1p(parts):
        return torch.cat(parts).double().cpu().numpy() * scaler.scale_ + scaler.mean_

    return to_log1p(reg), to_log1p(served), (correct / labeled if labeled else float("nan"))


@dataclass
class Context:
    """Everything a method may use - all from the dataset's training split
    except te, which a method only reads its inputs from (x_*, past_*, ips)."""
    train_g: list
    val_g: list
    test_g: list
    tr: dict        # tabulate() of the train split
    te: dict        # tabulate() of the test split
    scaler: object  # target scaler: log1p = scaled * scale_ + mean_
    device: object
    patience: int
    epochs: int
    frames: tuple = ()   # window_frames(): (feature_df, target_df) per window, per split
    ip_to_idx: dict = field(default_factory=dict)  # IP -> node index of every graph
    cache: dict = field(default_factory=dict)      # a method's inputs, reused across seeds


@dataclass(frozen=True)
class Method:
    label: str      # row name in the tables
    fn: object      # fn(ctx, seed, **params) -> (pred_reg, pred_served, extra dict)
    seeded: bool    # run once per --seeds value, else once


def _global_mean(ctx, seed):
    m = ctx.tr["y_reg"].mean(0)
    return np.tile(m, (len(ctx.te["y_reg"]), 1)), np.tile(m, (len(ctx.te["served_ips"]), 1)), {}


def _historical_mean(ctx, seed):
    m = ctx.tr["y_reg"].mean(0)
    hist = pd.DataFrame(ctx.tr["y_reg"], columns=TARGET_COLS).groupby(np.array(ctx.tr["reg_ips"])).mean()

    def historical(ips):
        return np.array([hist.loc[ip].values if ip in hist.index else m for ip in ips])

    return historical(ctx.te["reg_ips"]), historical(ctx.te["served_ips"]), {}


def _persistence(ctx, seed):
    return ctx.te["past_reg"], ctx.te["past_served"], {}


def _ridge(ctx, seed):
    model = Ridge(alpha=1.0).fit(ctx.tr["x_reg"], ctx.tr["y_reg"])
    return model.predict(ctx.te["x_reg"]), model.predict(ctx.te["x_served"]), {}


def _random_forest(ctx, seed):
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=seed,
                                  n_jobs=-1).fit(ctx.tr["x_reg"], ctx.tr["y_reg"])
    return model.predict(ctx.te["x_reg"]), model.predict(ctx.te["x_served"]), {}


def _graphsage(ctx, seed):
    model = train_graphsage(ctx.train_g, ctx.val_g, ctx.scaler, seed, ctx.patience, ctx.device,
                            ctx.epochs)
    reg, served, _ = gnn_predictions(model, ctx.test_g, ctx.scaler, ctx.device, fused=False)
    return reg, served, {}


def _fused(ctx, seed, weight):
    model = train_fused_model(ctx.train_g, ctx.val_g, ctx.scaler, weight, seed, ctx.patience,
                              ctx.device, epochs=ctx.epochs, two_stage=True)
    reg, served, slice_acc = gnn_predictions(model, ctx.test_g, ctx.scaler, ctx.device, fused=True)
    return reg, served, {"slice_acc": slice_acc}


def _ahstgnn(ctx, seed):
    return (*benchmark_models.train_ahstgnn(ctx, seed), {})


def _netflow_mgae(ctx, seed):
    return (*benchmark_models.train_mgae(ctx, seed), {})


# Key -> method; --methods picks keys, tables show labels. "fused" runs once
# per --weights value.
METHODS = {
    "global-mean": Method("Global mean", _global_mean, seeded=False),
    "historical-mean": Method("Historical mean", _historical_mean, seeded=False),
    "persistence": Method("Persistence", _persistence, seeded=False),
    "ridge": Method("Ridge (node features)", _ridge, seeded=False),
    "random-forest": Method("Random forest (node features)", _random_forest, seeded=True),
    "graphsage": Method("GraphSAGE, no LSTM", _graphsage, seeded=True),
    "ahstgnn": Method("AHSTGNN (Wang et al. 2023), adapted", _ahstgnn, seeded=True),
    "netflow-mgae": Method("NetFlow masked graph autoencoder (2026), re-implemented", _netflow_mgae,
                           seeded=True),
    "fused": Method("Fused GNN+LSTM (two-stage), lambda={weight:g}", _fused, seeded=True),
}


def run(dataset, methods, weights, seeds, patience, epochs, stride=None, lstm_checkpoint=None):
    """Every method in `methods` (METHODS keys) on one datasets.Dataset.
    Returns ({label: [score dict per run]}, ground truth zero %)."""
    device = get_device()
    stride = stride or dataset.stride
    lstm_ckpt = Path(lstm_checkpoint or dataset.lstm_checkpoint)
    if not lstm_ckpt.exists():
        raise FileNotFoundError(
            f"{dataset.name}: no LSTM checkpoint at {lstm_ckpt}. Train one on this dataset first:\n"
            + datasets.lstm_commands(dataset, lstm_ckpt))
    print(f"=== {dataset.name}: window {dataset.window_size} flows, horizon "
          f"{dataset.horizon_seconds:g} s, stride {stride}, LSTM {lstm_ckpt}")
    df, pkt_len_max = dataset.load()
    df, train_g, val_g, test_g, ip_to_idx, ts = prepare(
        None, device, stride=stride, window_size=dataset.window_size,
        horizon_seconds=dataset.horizon_seconds, lstm_checkpoint=lstm_ckpt, df=df)
    # The consistency loss and the inconsistent-% metric take the capture's
    # own packet bound from the target scaler (train_gnn.consistency_gaps).
    ts.pkt_len_max = pkt_len_max
    frames = window_frames(df, dataset.window_size, dataset.horizon_seconds, stride)
    ctx = Context(train_g, val_g, test_g, tabulate(train_g, frames[0], ip_to_idx, ts),
                  tabulate(test_g, frames[2], ip_to_idx, ts), ts, device, patience, epochs,
                  frames=frames, ip_to_idx=ip_to_idx)
    print(f"test: {len(ctx.te['y_reg'])} nodes with a target, {len(ctx.te['served_ips'])} served")

    rows = defaultdict(list)  # label -> [score dict per run]
    for key in methods:
        method = METHODS[key]
        for params in ([{"weight": w} for w in weights] if key == "fused" else [{}]):
            label = method.label.format(**params)
            for seed in (seeds if method.seeded else [0]):
                t0 = time.time()
                reg, served, extra = method.fn(ctx, seed, **params)
                s = score(reg, ctx.te["y_reg"], served, ts)
                s.update(extra, seconds=time.time() - t0)
                rows[label].append(s)
                print(f"@@ {dataset.name} | {label} seed={seed} served MAE={s['mae']:.4f} "
                      f"zero={s['zero_pct']:.1f}% inconsistent={s['inconsistent_pct']:.1f}%",
                      flush=True)
    return dict(rows), float(100 * (ctx.te["y_reg"] <= 0).any(1).mean())


def fmt(runs, key, d=3, latex=False):
    a = np.array([r[key] for r in runs], dtype=float)
    pm = r" $\pm$ " if latex else " ± "
    return f"{a.mean():.{d}f}" + (f"{pm}{a.std():.{d}f}" if len(a) > 1 else "")


def tables(rows, truth_zero, stride, dataset=""):
    md, tex = [], []
    lam = [m for m in rows if m.startswith("Fused")]

    md += [f"## Benchmark {dataset} (test split, served predictions, stride {stride})", "",
           "| Method | Runs | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ |",
           "|---|---|---|---|---|---|"]
    md += [f"| {m} | {len(r)} | {fmt(r, 'mae')} | {fmt(r, 'r2')} | {fmt(r, 'zero_pct', 1)} | "
           f"{fmt(r, 'inconsistent_pct', 1)} |" for m, r in rows.items()]
    md += [f"| Ground truth (reference) | – | 0 | 1 | {truth_zero:.1f} | 0.0 |", ""]

    md += [f"## Consistency weight λ (fused GNN+LSTM, two-stage, test split, stride {stride})", "",
           "| λ | Served MAE (log1p) ↓ | R² (log1p) ↑ | Zero predictions % ↓ | Inconsistent % ↓ | "
           "Slice accuracy ↑ | Train time (s) |", "|---|---|---|---|---|---|---|"]
    md += [f"| {m.split('=')[1]} | {fmt(rows[m], 'mae')} | {fmt(rows[m], 'r2')} | "
           f"{fmt(rows[m], 'zero_pct', 1)} | {fmt(rows[m], 'inconsistent_pct', 1)} | "
           f"{fmt(rows[m], 'slice_acc')} | {fmt(rows[m], 'seconds', 0)} |" for m in lam]
    md.append("")

    md += ["## Served MAE per target (log1p, test split)", "",
           "| Method | " + " | ".join(TARGET_COLS) + " |", "|---|" + "---|" * len(TARGET_COLS)]
    md += [f"| {m} | " + " | ".join(f"{np.mean([x['mae_per_target'][t] for x in r]):.3f}"
                                    for t in TARGET_COLS) + " |" for m, r in rows.items()]

    tex += [r"\begin{table}[ht]", r"\centering", r"\begin{tabular}{lcccc}", r"\toprule",
            r"Method & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ "
            r"& Inconsistent (\%) $\downarrow$ \\", r"\midrule"]
    tex += [f"{m.replace('lambda', r'$\lambda$')} & {fmt(r, 'mae', latex=True)} & "
            f"{fmt(r, 'r2', latex=True)} & {fmt(r, 'zero_pct', 1, latex=True)} & "
            f"{fmt(r, 'inconsistent_pct', 1, latex=True)} \\\\" for m, r in rows.items()]
    tex += [r"\midrule", f"Ground truth & 0 & 1 & {truth_zero:.1f} & 0.0 \\\\", r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{Test-split comparison on the same windows and nodes (window stride {stride}); "
            r"log1p space, after the inference clamp to $\geq 0$. Mean $\pm$ std over seeds.}",
            r"\end{table}", "",
            r"\begin{table}[ht]", r"\centering", r"\begin{tabular}{lccccc}", r"\toprule",
            r"$\lambda$ & Served MAE $\downarrow$ & $R^2$ $\uparrow$ & Zero pred.\ (\%) $\downarrow$ "
            r"& Inconsistent (\%) $\downarrow$ & Slice acc.\ $\uparrow$ \\", r"\midrule"]
    tex += [f"{m.split('=')[1]} & {fmt(rows[m], 'mae', latex=True)} & {fmt(rows[m], 'r2', latex=True)} & "
            f"{fmt(rows[m], 'zero_pct', 1, latex=True)} & {fmt(rows[m], 'inconsistent_pct', 1, latex=True)} & "
            f"{fmt(rows[m], 'slice_acc', latex=True)} \\\\" for m in lam]
    tex += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{Effect of the moment-consistency weight $\lambda$ (fused GNN+LSTM, two-stage "
            rf"training, test split, "
            rf"window stride {stride}).}}",
            r"\end{table}"]
    return "\n".join(md), "\n".join(tex)


def comparison(out_dir):
    """Methods x datasets over every <dataset>_stride<s>.json in out_dir:
    served MAE (R2), mean over seeds. Returns the Markdown table."""
    results = {}
    for path in sorted(out_dir.glob("*_stride*.json")):
        data = json.loads(path.read_text())
        results[f"{data.get('dataset', path.stem)} (stride {data['stride']})"] = data["rows"]
    if not results:
        return ""
    labels = list(dict.fromkeys(m for rows in results.values() for m in rows))
    md = ["## Served MAE (log1p) ↓, R² in brackets - every dataset in this folder", "",
          "| Method | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for m in labels:
        cells = [f"{fmt(rows[m], 'mae')} ({fmt(rows[m], 'r2')})" if m in rows else "–"
                 for rows in results.values()]
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Baselines vs the fused model, per dataset.")
    parser.add_argument("--dataset", nargs="+", default=["variot"], choices=sorted(datasets.DATASETS),
                        help="Datasets to benchmark (datasets.py), one after another.")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS),
                        help="Methods to run (default: all).")
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.03, 0.1, 0.3, 1.0, 3.0],
                        help="Consistency weights lambda for the fused model.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--stride", type=int, default=None,
                        help="Flows between window starts; default: the dataset's own (datasets.py). "
                             "Equal to the window size gives non-overlapping windows.")
    parser.add_argument("--lstm-checkpoint", default=None,
                        help="LSTM to fuse instead of the dataset's own (one dataset only).")
    parser.add_argument("--out-dir", default=str(OUT_DIR),
                        help="Where <dataset>_stride<stride>.json/.md and comparison.md go.")
    parser.add_argument("--compare-only", action="store_true",
                        help="Only rebuild comparison.md from the .json files already in --out-dir.")
    args = parser.parse_args()
    if args.lstm_checkpoint and len(args.dataset) > 1:
        parser.error("--lstm-checkpoint applies to a single --dataset")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.compare_only:
        for name in args.dataset:
            dataset = datasets.get(name)
            stride = args.stride or dataset.stride
            rows, truth_zero = run(dataset, args.methods, args.weights, args.seeds, args.patience,
                                   args.epochs, stride=stride, lstm_checkpoint=args.lstm_checkpoint)
            md, tex = tables(rows, truth_zero, stride, dataset.name)
            out = out_dir / f"{dataset.name}_stride{stride}"
            out.with_suffix(".json").write_text(json.dumps(
                {"dataset": dataset.name, "rows": rows, "truth_zero_pct": truth_zero,
                 "stride": stride, "window_size": dataset.window_size,
                 "horizon_seconds": dataset.horizon_seconds}, indent=1, default=float))
            out.with_suffix(".md").write_text(md + "\n\n## LaTeX\n\n```latex\n" + tex + "\n```\n",
                                              encoding="utf-8")
            print("\n" + md)
            print(f"\nWrote {out}.json and {out}.md")

    table = comparison(out_dir)
    if table:
        (out_dir / "comparison.md").write_text(table + "\n", encoding="utf-8")
        print("\n" + table + f"\n\nWrote {out_dir / 'comparison.md'}")
