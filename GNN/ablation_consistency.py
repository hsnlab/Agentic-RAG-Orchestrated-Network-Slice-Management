"""
ablation_consistency.py
========================
Ablation for the moment-consistency loss (train_gnn.compute_consistency_loss):
trains the fused LSTM+GNN model once per (consistency weight, seed) on the
SAME preprocessed data, windows and scalers, then prints mean +- std over
seeds of the test/val metrics and of the physical-consistency violation
rates of the served predictions.

Same pipeline and defaults as train_fused.py's CLI (window 1500, horizon
600 s, hidden 128, 3 layers, FiLM fusion, lr 0.0015, batch 16). Writes NO
model checkpoint - only the per-run metrics, as JSON.

    python ablation_consistency.py --weights 0 0.1 1 --seeds 0 1 2
"""

import argparse
import json
import random
import time
from collections import defaultdict

import numpy as np
import torch

import gnn_config
from fusion import load_canonical_df
from network_traffic_model import load_model as load_lstm
from graph_builder import build_windowed_graphs_from_df
from slice_labeling import SLICE_CLASSES
from train_fused import build_lstm_series
from train_gnn import (FusedGraphSAGEModel, train_model, train_two_stage, evaluate_detailed,
                       get_device)


def prepare(data_path, device, stride=None, window_size=1500, horizon_seconds=600.0,
            lstm_checkpoint=None, df=None):
    """The canonical dataframe and the windowed graphs every run shares -
    same steps as train_fused.run_fused_training; stride as in
    graph_builder.build_windowed_graphs_from_df (None = non-overlapping).
    df: an already preprocessed dataframe (datasets.Dataset.load) instead
    of reading data_path. lstm_checkpoint: the LSTM trained on this data
    (default outputs/lstm_weights.pt).
    Returns (df, train_graphs, val_graphs, test_graphs, ip_to_idx, target_scaler)."""
    lstm_ckpt = str(lstm_checkpoint or gnn_config.OUTPUT_DIR / "lstm_weights.pt")
    if df is None:
        df = load_canonical_df(data_path, filter_outliers=True, label_slices=True)
    lstm = load_lstm(lstm_ckpt, num_hidden=128, dropout=0.2)
    lstm.eval()
    for p in lstm.parameters():
        p.requires_grad = False
    lstm.to(device)
    series = build_lstm_series(df, lstm_ckpt, n_clusters=5, wes_alpha=0.5)
    train_g, val_g, test_g, ip_to_idx, _, _, target_scaler = build_windowed_graphs_from_df(
        df, window_size=window_size, lstm_model=lstm, lstm_series=series, lstm_lookback=48,
        lstm_device=device, horizon_seconds=horizon_seconds, stride=stride,
    )
    return df, train_g, val_g, test_g, ip_to_idx, target_scaler


def train_fused_model(train_g, val_g, target_scaler, weight, seed, patience, device,
                      epochs=10000, two_stage=False):
    """One seeded FusedGraphSAGEModel with train_fused.py's model and
    optimiser defaults. The slice head trains jointly with the regression
    unless two_stage (train_gnn.train_two_stage)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = FusedGraphSAGEModel(
        in_channels=train_g[0].num_node_features, hidden_channels=128,
        out_channels=train_g[0].y.shape[1],
        lstm_context_dim=train_g[0].context.shape[1],
        num_layers=3, dropout=0.3, use_batchnorm=True, fusion_mode="film",
        num_slice_classes=len(SLICE_CLASSES),
    )
    train = train_two_stage if two_stage else train_model
    return train(model, train_g, val_g, target_scaler, epochs=epochs,
                 lr=0.0015, weight_decay=0.0001, patience=patience,
                 grad_clip=0.5, batch_size=16, device=device, fused=True,
                 consistency_weight=weight)


def run(data_path, weights, seeds, patience, out_path):
    device = get_device()
    _, train_g, val_g, test_g, _, target_scaler = prepare(data_path, device)

    runs = []
    for w in weights:
        for seed in seeds:
            t0 = time.time()
            model = train_fused_model(train_g, val_g, target_scaler, w, seed, patience, device)
            runs.append({
                "weight": w, "seed": seed, "seconds": round(time.time() - t0, 1),
                "test": evaluate_detailed(model, test_g, target_scaler, device=device, fused=True),
                "val":  evaluate_detailed(model, val_g,  target_scaler, device=device, fused=True),
            })
            # Rewritten after every run so a long sweep can be inspected early.
            with open(out_path, "w") as f:
                json.dump(runs, f, indent=1, default=float)
    return runs


def summarize(runs, split="test"):
    by_w = defaultdict(list)
    for r in runs:
        by_w[r["weight"]].append(r)
    weights = sorted(by_w)
    targets = list(runs[0][split]["targets"])
    constraints = list(runs[0][split]["consistency"]["pred_served"])

    def row(label, get, pct=False, d=3):
        cells = []
        for w in weights:
            a = np.array([get(r) for r in by_w[w]], dtype=float) * (100 if pct else 1)
            cells.append(f"{a.mean():.{d}f} +- {a.std():.{d}f}")
        print(f"  {label:<30}" + "".join(f"{c:>20}" for c in cells))

    print(f"\n=== {split.upper()} - mean +- std over seeds "
          f"({', '.join(f'w={w}: {len(by_w[w])}' for w in weights)}) ===")
    print(f"  {'':<30}" + "".join(f"{'w=' + str(w):>20}" for w in weights))
    row("mean R2 (log1p)", lambda r: np.mean([r[split]["targets"][t]["r2_log1p"] for t in targets]))
    row("mean MAE (log1p)", lambda r: np.mean([r[split]["targets"][t]["mae_log1p"] for t in targets]))
    # Served = after predict_fused.py's clamp to >= 0: what the RAG gets, and
    # the fair comparison - a raw MAE also counts errors the clamp removes.
    row("mean MAE served (log1p)",
        lambda r: np.mean([r[split]["targets"][t]["mae_log1p_served"] for t in targets]))
    for t in targets:
        row(f"MAE served {t}", lambda r, t=t: r[split]["targets"][t]["mae_log1p_served"])
    row("slice accuracy", lambda r: r[split]["slice"]["accuracy"] if r[split]["slice"] else np.nan)
    print("  -- served predictions violating (%) --")
    for c in constraints:
        row(c[:30], lambda r, c=c: r[split]["consistency"]["pred_served"][c], pct=True, d=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Moment-consistency loss ablation.")
    parser.add_argument("--data-path", default=None,
                         help="Override CSV path. Defaults to gnn_config.DATA_SOURCE.")
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.1, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--out", default=str(gnn_config.OUTPUT_DIR / "ablation_consistency.json"))
    args = parser.parse_args()

    runs = run(args.data_path, args.weights, args.seeds, args.patience, args.out)
    summarize(runs, "test")
    summarize(runs, "val")
    print(f"\nPer-run metrics: {args.out}")
