"""
train_pooled.py

Trains a fresh GraphSAGE model on POOLED windowed graphs from several
CSVs (any mix of files — same device population, different days,
different domains, whatever you pass in), then evaluates generalization
on one or more held-out CSVs.

Design notes:
- Each input file is windowed SEPARATELY (own local ip_to_idx, own
  consecutive (feature_window_t, target_window_t+1) pairs), then pooled.
  Raw flow rows are never concatenated across files before windowing —
  that would pair a target window from one capture session with a
  feature window from a different one across the file boundary.
- Within each file, windows are split into train/val by time order
  BEFORE pooling (not a global shuffle), so validation stays "later in
  time" relative to training within each file's own timeline.
- node_scaler / edge_scaler / target_scaler are fit on the POOLED
  training windows only (not just the first window of one file, which
  is what the original build_windowed_graphs does).
- Holdout file(s) are preprocessed and windowed the same way, then
  scaled with the scalers fit on the pooled training set (never refit)
  and evaluated with the trained model — a genuine train/test split.
- Reporting reuses the overflow-safe metrics from eval.py (log1p-space
  MAE/RMSE that can't overflow, clipped Bytes/s metrics, clip-rate
  diagnostics).
- Holdout files are evaluated and reported BOTH individually and pooled,
  so a result that's dominated by one weird file is visible rather than
  averaged away.
- Random seed is fixed (--seed, default 42) so two runs with the same
  arguments are actually comparable — without this, weight init and
  DataLoader shuffling alone produce different results every run, which
  is easy to mistake for the effect of something you changed on purpose
  (file order, a hyperparameter, etc.).
- --domain-tags lets you label which files are which domain (e.g. "iot
  iot iot general") purely for REPORTING. Training is unaffected — still
  one shared model, one shared scaler set, pooled together exactly as
  before. This just lets you see a validation breakdown per domain
  instead of one number that hides how the pool is composed.
- Target scaler is now QuantileTransformer(output_distribution="normal")
  instead of StandardScaler.  StandardScaler left high-traffic flows
  (>1 MB/s) at |z| >> 3 in a multimodal log1p distribution, giving them
  <2% of the MSE gradient — causing the model to plateau at a mean-
  prediction of the dominant low-traffic mode.  QuantileTransformer maps
  every quantile to equal density so the model gets balanced gradient
  signal across quiet AND bursty flows.
- Loss is now weighted MSE: spike nodes (QT-scaled target > SPIKE_Z) get
  SPIKE_W× the base weight.  Tune SPIKE_Z / SPIKE_W near the top of this
  file.  Default: SPIKE_Z=1.0 (top ~16% of nodes), SPIKE_W=3.0.

Usage:
    python train_pooled.py \
        --train data_csv/dec_01.csv data_csv/dec_02.csv data_csv/general.csv \
        --domain-tags iot iot general \
        --holdout data_csv/nov_holdout.csv \
        --out trained_model_pooled.pt
"""
import argparse
import random

import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import QuantileTransformer

from preprocessing import preprocess
from graph_builder import (
    build_ip_index, build_node_features, build_edges, build_edge_weights,
    build_node_targets, build_train_mask,
    fit_scaler, apply_scaler, fit_edge_scaler, apply_edge_scaler,
    apply_target_scaler, inverse_target_scaler,
)
from train_gnn import GraphSAGEModel, train_model, get_device


# =========================
# REPLACEMENT: QuantileTransformer target scaler
# =========================
# The original StandardScaler leaves high-traffic flows (log1p > 14, i.e. >1 MB/s)
# at |z| >> 3, so MSE gives them <2% of the total gradient signal.  The model then
# finds a local minimum by accurately predicting quiet flows and ignoring spikes
# entirely — which is exactly the plateau seen in training curves.
#
# QuantileTransformer maps the target to N(0,1) via rank-based mapping regardless
# of the input distribution's shape.  Every quantile band contributes equally to
# the gradient, so the model is forced to learn high-traffic behaviour too.
def fit_target_scaler(y: torch.Tensor):
    scaler = QuantileTransformer(
        output_distribution="normal",
        n_quantiles=min(1000, len(y)),
        subsample=int(2e5),
        random_state=0,
    )
    y_scaled = scaler.fit_transform(y.cpu().numpy())
    return torch.tensor(y_scaled, dtype=torch.float), scaler


# =========================
# REPLACEMENT: Weighted MSE loss
# =========================
# After QT the target is ~N(0,1).  Nodes whose scaled target exceeds SPIKE_Z
# are "spike" nodes; they get SPIKE_W× the base MSE weight so the model cannot
# minimise the loss by ignoring them.
#
# Tuning guide:
#   SPIKE_Z = 1.0  →  top ~16% of nodes by traffic (aggressive; good starting point)
#   SPIKE_Z = 1.5  →  top ~7%  of nodes (focus on rarer but larger spikes)
#   SPIKE_W = 3.0  →  spike nodes are 3× more important than quiet nodes
#   SPIKE_W = 5.0  →  use if R² on high-traffic nodes is still poor after first run
SPIKE_Z = 1.0
SPIKE_W = 3.0

def compute_loss(pred, y, mask):
    p, t = pred[mask], y[mask]
    weights = torch.where(t > SPIKE_Z,
                          torch.full_like(t, SPIKE_W),
                          torch.ones_like(t))
    return (weights * (p - t) ** 2).mean()


# =========================
# HYPERPARAMETERS (matched to train_gnn.py's run_training() for a fair
# bigger-data-vs-original comparison — change here if you want to retune)
# =========================
LR = 0.0015
HIDDEN_CHANNELS = 64
NUM_LAYERS = 3
DROPOUT = 0.3
WEIGHT_DECAY = 0.0001
GRAD_CLIP = 0.5
BATCH_SIZE = 16
PATIENCE = 150


def set_seed(seed):
    """Without this, two runs of the same command differ from random weight
    init and DataLoader shuffling alone — that noise is easy to mistake for
    the effect of whatever you actually changed (file order, hyperparameters,
    etc.). Call this before model construction or any shuffling happens."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# =========================
# WINDOWING (same pairing semantics as graph_builder.build_windowed_graphs)
# =========================
def make_window_pairs(df, window_size):
    pairs = []
    n = len(df)
    for i in range(0, n - window_size, window_size):
        current = df.iloc[i:i + window_size]
        nxt = df.iloc[i + window_size:i + 2 * window_size]
        if len(nxt) < window_size:
            break
        pairs.append((current, nxt))
    return pairs


def build_raw_windows(path, window_size):
    """Preprocess one CSV and return its window pairs as raw (unscaled)
    tensors. Scaling happens later, once we've pooled across files."""
    df = preprocess(path)
    ip_to_idx = build_ip_index(df)
    pairs = make_window_pairs(df, window_size)

    raw_windows = []
    for current, nxt in pairs:
        x = build_node_features(current, ip_to_idx)
        edge_index, edge_attr = build_edges(current, ip_to_idx)
        edge_weight = build_edge_weights(current, ip_to_idx)
        mask = build_train_mask(current, ip_to_idx)
        y = build_node_targets(nxt, ip_to_idx)
        raw_windows.append({
            "x": x, "edge_index": edge_index, "edge_attr": edge_attr,
            "edge_weight": edge_weight, "y": y, "mask": mask,
            "num_nodes": len(ip_to_idx),
        })
    return raw_windows


def split_windows(raw_windows, train_ratio=0.85):
    n = len(raw_windows)
    cut = int(n * train_ratio)
    return raw_windows[:cut], raw_windows[cut:]


def collect_pooled(paths, window_size, train_ratio=0.85, tags=None):
    """tags, if given, must be the same length as paths — one label per
    file (e.g. "iot" / "general"). Every window pulled from paths[i] gets
    tagged with tags[i] in its dict under "domain". Tags are NEVER used
    for training or scaling — only for stratified reporting afterward.
    If tags is None, windows are untagged (domain=None), same behavior
    as before."""
    if tags is not None and len(tags) != len(paths):
        raise ValueError(f"--domain-tags has {len(tags)} entries but --train has {len(paths)} files")

    train_raw, val_raw = [], []
    for i, p in enumerate(paths):
        tag = tags[i] if tags is not None else None
        print(f"  Processing {p} ...")
        raw = build_raw_windows(p, window_size)
        for w in raw:
            w["domain"] = tag
        tr, va = split_windows(raw, train_ratio)
        print(f"    {len(raw)} window pairs -> {len(tr)} train / {len(va)} val")
        train_raw.extend(tr)
        val_raw.extend(va)
    return train_raw, val_raw


# =========================
# SCALING (fit once on pooled training windows, applied everywhere else)
# =========================
def fit_scalers_on_pool(train_raw):
    all_x = torch.cat([w["x"] for w in train_raw], dim=0)
    all_edge_attr = torch.cat([w["edge_attr"] for w in train_raw], dim=0)
    all_y = torch.cat([w["y"] for w in train_raw], dim=0)

    _, node_scaler = fit_scaler(all_x)
    _, edge_scaler = fit_edge_scaler(all_edge_attr)
    # Uses the local fit_target_scaler (QuantileTransformer), not graph_builder's
    _, target_scaler = fit_target_scaler(all_y)
    return node_scaler, edge_scaler, target_scaler


def windows_to_graphs(raw_windows, node_scaler, edge_scaler, target_scaler):
    graphs = []
    for w in raw_windows:
        x = apply_scaler(w["x"], node_scaler)
        edge_attr = apply_edge_scaler(w["edge_attr"], edge_scaler)
        y = apply_target_scaler(w["y"], target_scaler)
        graphs.append(Data(x=x, edge_index=w["edge_index"], edge_attr=edge_attr,
                            edge_weight=w["edge_weight"], y=y, train_mask=w["mask"],
                            num_nodes=w["num_nodes"]))
    return graphs


# =========================
# EVALUATION (overflow-safe, same approach as eval.py)
# =========================
@torch.no_grad()
def evaluate_detailed(model, graphs, target_scaler, clip_log1p=50.0, device=None):
    model.eval()
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
        if device is not None:
            data = data.to(device)
        out = model(data.x, data.edge_index)
        total_loss += compute_loss(out, data.y, data.train_mask).item()
        all_preds.append(out[data.train_mask])
        all_true.append(data.y[data.train_mask])

    preds = torch.cat(all_preds)
    true = torch.cat(all_true)

    pred_log1p = inverse_target_scaler(preds, target_scaler, apply_expm1=False)
    y_log1p = inverse_target_scaler(true, target_scaler, apply_expm1=False)

    mae_log1p = torch.mean(torch.abs(pred_log1p - y_log1p)).item()
    rmse_log1p = torch.sqrt(torch.mean((pred_log1p - y_log1p) ** 2)).item()

    frac_clipped_pred = (pred_log1p > clip_log1p).float().mean().item()

    pred_clipped = torch.clamp(pred_log1p, max=clip_log1p)
    y_clipped = torch.clamp(y_log1p, max=clip_log1p)
    pred_orig = torch.from_numpy(np.expm1(pred_clipped.double().numpy()))
    y_orig = torch.from_numpy(np.expm1(y_clipped.double().numpy()))

    mae = torch.mean(torch.abs(pred_orig - y_orig)).item()
    rmse = torch.sqrt(torch.mean((pred_orig - y_orig) ** 2)).item()
    median_ae = torch.median(torch.abs(pred_orig - y_orig)).item()
    ss_res = torch.sum((y_orig - pred_orig) ** 2)
    ss_tot = torch.sum((y_orig - y_orig.mean()) ** 2)
    r2 = (1 - ss_res / ss_tot).item() if ss_tot > 0 else float("nan")
    p95 = torch.quantile(torch.abs(pred_orig - y_orig), 0.95).item()

    return {
        "loss": total_loss / max(len(graphs), 1),
        "mae_log1p": mae_log1p, "rmse_log1p": rmse_log1p,
        "mae": mae, "rmse": rmse, "median_ae": median_ae, "r2": r2, "p95": p95,
        "y_mean": y_orig.mean().item(), "n_windows": len(graphs),
        "frac_clipped_pred": frac_clipped_pred,
    }


def print_results(tag, r):
    print(f"\n=== {tag} ===")
    print(f"  Windows:        {r['n_windows']}")
    print(f"  Loss (scaled):  {r['loss']:.4f}")
    print(f"  MAE (log1p):    {r['mae_log1p']:.4f}   <- safest cross-domain metric, never overflows")
    print(f"  RMSE (log1p):   {r['rmse_log1p']:.4f}")
    print(f"  Predictions clipped: {100*r['frac_clipped_pred']:.2f}%")
    print(f"  MAE:            {r['mae']:.2f} Bytes/s")
    print(f"  Median AE:      {r['median_ae']:.2f} Bytes/s")
    print(f"  RMSE:           {r['rmse']:.2f} Bytes/s")
    print(f"  R2:             {r['r2']:.3f}")
    print(f"  P95 error:      {r['p95']:.2f} Bytes/s")
    print(f"  Target mean:    {r['y_mean']:.2f} Bytes/s")
    if r["y_mean"] > 0:
        print(f"  MAE % of mean:  {100 * r['mae'] / r['y_mean']:.1f}%")


# =========================
# MAIN
# =========================
def main(args):
    set_seed(args.seed)
    print(f"Seed: {args.seed}")
    device = get_device()

    print("Collecting and windowing training files (pooled training set)...")
    train_raw, val_raw = collect_pooled(args.train, args.window_size, args.train_ratio, tags=args.domain_tags)
    print(f"\nPooled training files: {len(train_raw)} train windows | {len(val_raw)} val windows")
    if not train_raw or not val_raw:
        raise ValueError("Not enough windows after splitting — check window_size vs file sizes, "
                          "or lower --train-ratio if val ended up empty.")

    print("\nFitting scalers on pooled TRAIN windows only...")
    node_scaler, edge_scaler, target_scaler = fit_scalers_on_pool(train_raw)

    train_graphs = windows_to_graphs(train_raw, node_scaler, edge_scaler, target_scaler)
    val_graphs = windows_to_graphs(val_raw, node_scaler, edge_scaler, target_scaler)

    model = GraphSAGEModel(
        in_channels=train_graphs[0].num_node_features,
        hidden_channels=HIDDEN_CHANNELS,
        out_channels=1,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
        use_batchnorm=True,
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("NOTE: the per-epoch 'Val MAE/RMSE' printed during training (from train_gnn.train_model) "
          "is in log1p-space, not real Bytes/s. The results below ARE converted correctly.")

    # Patch train_gnn's compute_loss so train_model (which imports it at the top
    # of that module) uses our weighted MSE instead of the original plain MSE.
    import train_gnn as _tg
    _tg.compute_loss = compute_loss

    print("\nTraining on pooled data...")
    model = train_model(
        model, train_graphs, val_graphs, target_scaler,
        epochs=args.epochs, lr=LR, weight_decay=WEIGHT_DECAY,
        patience=PATIENCE, grad_clip=GRAD_CLIP, batch_size=BATCH_SIZE,
        device=device,
    )

    print("\nEvaluating on pooled validation windows (in-distribution check)...")
    val_results = evaluate_detailed(model, val_graphs, target_scaler, device=device)
    print_results("POOLED VALIDATION (in-distribution, ALL DOMAINS)", val_results)

    if args.domain_tags is not None:
        domains_present = sorted(set(w["domain"] for w in val_raw))
        for dom in domains_present:
            dom_val_raw = [w for w in val_raw if w["domain"] == dom]
            dom_val_graphs = windows_to_graphs(dom_val_raw, node_scaler, edge_scaler, target_scaler)
            dom_results = evaluate_detailed(model, dom_val_graphs, target_scaler, device=device)
            print_results(f"POOLED VALIDATION — DOMAIN: {dom}", dom_results)

    holdout_raw_all = []
    for path in args.holdout:
        print(f"\nPreprocessing held-out file: {path}")
        raw = build_raw_windows(path, args.window_size)
        print(f"  {len(raw)} window pairs")
        if not raw:
            print(f"  WARNING: no window pairs for {path} — skipping (check window_size vs file size).")
            continue
        graphs = windows_to_graphs(raw, node_scaler, edge_scaler, target_scaler)
        r = evaluate_detailed(model, graphs, target_scaler, device=device)
        print_results(f"HOLDOUT TEST: {path}", r)
        holdout_raw_all.extend(raw)

    if len(args.holdout) > 1 and holdout_raw_all:
        pooled_holdout_graphs = windows_to_graphs(holdout_raw_all, node_scaler, edge_scaler, target_scaler)
        pooled_holdout_results = evaluate_detailed(model, pooled_holdout_graphs, target_scaler, device=device)
        print_results("HOLDOUT TEST: ALL FILES POOLED", pooled_holdout_results)

    print(f"\nSaving model to: {args.out}")
    torch.save({
        "model_state": model.state_dict(),
        "model_config": {
            "in_channels": train_graphs[0].num_node_features,
            "hidden_channels": HIDDEN_CHANNELS,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "use_batchnorm": True,
        },
        "node_scaler": node_scaler,
        "edge_scaler": edge_scaler,
        "target_scaler": target_scaler,
        "window_size": args.window_size,
        "seed": args.seed,
        "trained_on": list(args.train),
        "domain_tags": args.domain_tags,
        "tested_on": list(args.holdout),
        # No single ip_to_idx saved: each file gets its own at inference
        # time (see eval.py) — node indices are local bookkeeping, not
        # something the model's weights depend on.
    }, args.out)
    print("Done.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train on pooled CSVs, evaluate on one or more held-out CSVs."
    )
    p.add_argument("--train", nargs="+", required=True,
                    help="Paths to one or more CSVs to pool for training")
    p.add_argument("--domain-tags", nargs="+", default=None,
                    help="Optional, one label per --train file (e.g. iot iot iot general). "
                         "Never affects training/scaling — only enables stratified "
                         "validation reporting per domain.")
    p.add_argument("--holdout", nargs="+", required=True,
                    help="Paths to one or more held-out CSVs (test set), evaluated "
                         "individually and pooled")
    p.add_argument("--window-size", type=int, default=1000)
    p.add_argument("--train-ratio", type=float, default=0.85,
                    help="Per-file time-based split of windows into train/val")
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42,
                    help="Random seed — keep this fixed across runs you want to compare")
    p.add_argument("--out", default="trained_model_pooled.pt")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())