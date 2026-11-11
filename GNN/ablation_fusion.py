"""
ablation_fusion.py
===================
Why does the fused GNN+LSTM predict worse than plain GraphSAGE
(benchmark.py: served MAE ~0.33 vs ~0.25)? Three suspects, switched off one
at a time and together, on the same windows, nodes, targets and seeds:

  LSTM context    "zero" feeds FiLM an all-zero context. FiLM is
                  identity-initialised (fusion.LSTMContextFusion), so it
                  reduces to a learned constant scale/shift: no LSTM
                  information, nothing else about the model changes.
  slice loss      the slice-classification cross-entropy trained alongside
                  the 7 regression targets.
  early stopping  train_model stops - and steps the LR scheduler - on
                  evaluate()'s validation loss, which for the fused model is
                  compute_fused_loss: the 7 regression losses AND the slice
                  cross-entropy averaged together. "regression" hides the
                  slice labels from the validation graphs only, so the model
                  still learns slices but stops on regression alone.

The fix, two-stage training (train_gnn.train_two_stage, now train_fused.py's
default), is the "two-stage" variant: the GNN trains with no slice loss,
then the slice head alone on the frozen model.

Plain GraphSAGE (benchmark.py's best row) is re-run as the reference, since
results move between runs (the GPU scatter ops in the graph layers are not
deterministic). consistency_weight is 0 throughout, to isolate the fusion.
Writes <out>.json and <out>.md; no model checkpoint.

    python ablation_fusion.py --data-path ../Engine/iot_flows.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import gnn_config
from ablation_consistency import prepare, train_fused_model
from benchmark import window_frames, tabulate, score, gnn_predictions, train_graphsage
from train_gnn import get_device

# (label, LSTM context, slice head training, early stopping on) - slice head
# training: "joint" = cross-entropy in the training loss next to the
# regression, "off" = never trained, "two-stage" = train_gnn.train_two_stage
VARIANTS = [
    ("Fused, joint (previous default)",         True,  "joint",     "regression + slice"),
    ("Fused, joint, stop on regression",        True,  "joint",     "regression"),
    ("Fused, no slice loss",                    True,  "off",       "regression"),
    ("Fused, two-stage (new default)",          True,  "two-stage", "regression"),
    ("Fused, zero context",                     False, "joint",     "regression + slice"),
    ("Fused, zero context, stop on regression", False, "joint",     "regression"),
    ("Fused, zero context, no slice loss",      False, "off",       "regression"),
]
REFERENCE = "GraphSAGE (no LSTM, no slice head)"


def variant(graphs, context=True, slice_labels=True):
    """Copies of the graphs, optionally with the LSTM context zeroed and/or
    the slice labels hidden - an all-False slice_mask makes
    compute_fused_loss skip the cross-entropy, in training and validation
    alike. Copies also keep the originals on the CPU: Data.to(device) moves
    a graph in place."""
    out = []
    for g in graphs:
        g = g.clone()
        if not context:
            g.context = torch.zeros_like(g.context)
        if not slice_labels:
            g.slice_mask = torch.zeros_like(g.slice_mask)
        out.append(g)
    return out


def run(data_path, seeds, patience, epochs):
    device = get_device()
    df, train_g, val_g, test_g, ip_to_idx, ts = prepare(data_path, device)
    _, _, test_f = window_frames(df, 1500, 600.0)  # prepare()'s defaults
    te = tabulate(test_g, test_f, ip_to_idx, ts)

    rows = {}
    for label, context, slice_mode, stop_on in VARIANTS:
        labeled = slice_mode != "off"
        train_v = variant(train_g, context, slice_labels=labeled)
        # two-stage hides the labels from its stage 1 itself and stage 2 needs them
        val_v = variant(val_g, context, slice_labels=labeled and (slice_mode == "two-stage"
                                                                  or stop_on == "regression + slice"))
        test_v = variant(test_g, context)  # slice labels kept, to score slice accuracy
        rows[label] = []
        for seed in seeds:
            model = train_fused_model(train_v, val_v, ts, 0.0, seed, patience, device, epochs=epochs,
                                      two_stage=slice_mode == "two-stage")
            reg, served, slice_acc = gnn_predictions(model, test_v, ts, device, fused=True)
            s = score(reg, te["y_reg"], served, ts)
            s.update(slice_acc=slice_acc if labeled else float("nan"), best_epoch=model.best_epoch)
            rows[label].append(s)
            print(f"@@ {label} | seed={seed} served MAE={s['mae']:.4f} "
                  f"best epoch={model.best_epoch}", flush=True)

    rows[REFERENCE] = []
    for seed in seeds:
        model = train_graphsage(variant(train_g), variant(val_g), ts, seed, patience, device, epochs)
        reg, served, _ = gnn_predictions(model, variant(test_g), ts, device, fused=False)
        s = score(reg, te["y_reg"], served, ts)
        s.update(slice_acc=float("nan"), best_epoch=model.best_epoch)
        rows[REFERENCE].append(s)
        print(f"@@ {REFERENCE} | seed={seed} served MAE={s['mae']:.4f} "
              f"best epoch={model.best_epoch}", flush=True)
    return rows


def cell(runs, key, d=3):
    a = np.array([r[key] for r in runs], dtype=float)
    if np.isnan(a).all():
        return "–"
    return f"{np.nanmean(a):.{d}f} ± {np.nanstd(a):.{d}f}"


def table(rows):
    setup = {label: ("on" if c else "zero", s, stop) for label, c, s, stop in VARIANTS}
    setup[REFERENCE] = ("–", "–", "regression")
    lines = ["| Variant | LSTM context | Slice head training | Early stopping on | Served MAE (log1p) ↓ | R² ↑ | "
             "Zero % ↓ | Inconsistent % ↓ | Slice accuracy ↑ | Best epoch |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for label, runs in rows.items():
        lines.append(f"| {label} | {' | '.join(setup[label])} | {cell(runs, 'mae')} | {cell(runs, 'r2')} | "
                     f"{cell(runs, 'zero_pct', 1)} | {cell(runs, 'inconsistent_pct', 1)} | "
                     f"{cell(runs, 'slice_acc')} | {cell(runs, 'best_epoch', 0)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Which part of the fusion costs accuracy?")
    parser.add_argument("--data-path", default=None,
                         help="Override CSV path. Defaults to gnn_config.DATA_SOURCE.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--out", default=str(gnn_config.OUTPUT_DIR / "ablation_fusion"),
                         help="Output path without extension: writes <out>.json and <out>.md.")
    args = parser.parse_args()

    rows = run(args.data_path, args.seeds, args.patience, args.epochs)
    md = table(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(rows, indent=1, default=float))
    Path(args.out + ".md").write_text("## Fusion ablation (test split, served predictions, lambda = 0)\n\n"
                                      + md + "\n", encoding="utf-8")
    print("\n" + md)
    print(f"\nWrote {args.out}.json and {args.out}.md")
