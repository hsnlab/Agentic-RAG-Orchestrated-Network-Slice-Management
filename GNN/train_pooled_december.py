"""
train_pooled_december.py

Trains a fresh GraphSAGE model on POOLED windowed graphs from several
December CSVs (same device mix, different days/sessions), then evaluates
generalization on a held-out November CSV from the same device mix.

This is a real retrain — not the zero-shot test from eval.py. The goal
here is different: does more training data (pooled across days) produce
a model that holds up on a later, unseen period of the same deployment?

Design notes:
- Each December file is windowed SEPARATELY (own local ip_to_idx, own
  consecutive (feature_window_t, target_window_t+1) pairs), then pooled.
  Raw flow rows are never concatenated across files before windowing —
  that would pair a target window from one capture session with a
  feature window from a different one across the file boundary.
- Within each file, windows are split into train/val by time order
  BEFORE pooling (not a global shuffle), so validation stays "later in
  time" relative to training within each file's own timeline.
- node_scaler / edge_scaler / target_scaler are fit on the POOLED
  training windows only (not just the first window of one file, which
  is what the original build_windowed_graphs does) — this directly
  addresses the scaler-on-one-window weakness flagged earlier.
- The November file is preprocessed and windowed the same way, then
  scaled with the scalers fit on December (never refit) and evaluated
  with the model trained on December — a genuine train/test split
  across time periods.
- Reporting reuses the overflow-safe metrics from eval.py (log1p-space
  MAE/RMSE that can't overflow, clipped Bytes/s metrics, clip-rate
  diagnostics) since a multi-day pooled model can still hit edge cases
  on unseen data.

Usage:
    python train_pooled_december.py \
        --december data_csv/dec_01.csv data_csv/dec_02.csv data_csv/dec_03.csv \
        --november data_csv/nov_01.csv \
        --out trained_model_dec_pool.pt
    
    Example: python GNN/train_pooled_december.py --december data-20221201.csv data-20221202.csv data-20221203.csv data-20221204.csv data-20221205.csv data-20221206.csv data-20221207.csv --november data-20221102.csv
"""
import argparse

import numpy as np
import torch
from torch_geometric.data import Data

from preprocessing import preprocess
from graph_builder import (
    build_ip_index, build_node_features, build_edges, build_edge_weights,
    build_node_targets, build_train_mask,
    fit_scaler, apply_scaler, fit_edge_scaler, apply_edge_scaler,
    fit_target_scaler, apply_target_scaler, inverse_target_scaler,
)
from train_gnn import GraphSAGEModel, train_model, compute_loss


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


def collect_pooled_december(paths, window_size, train_ratio=0.85):
    train_raw, val_raw = [], []
    for p in paths:
        print(f"  Processing {p} ...")
        raw = build_raw_windows(p, window_size)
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
def evaluate_detailed(model, graphs, target_scaler, clip_log1p=50.0):
    model.eval()
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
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
    print(f"  MAE (log1p):    {r['mae_log1p']:.4f}   <- safest cross-period metric, never overflows")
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
    print("Collecting and windowing December files (pooled training set)...")
    train_raw, val_raw = collect_pooled_december(args.december, args.window_size, args.train_ratio)
    print(f"\nPooled December: {len(train_raw)} train windows | {len(val_raw)} val windows")
    if not train_raw or not val_raw:
        raise ValueError("Not enough windows after splitting — check window_size vs file sizes, "
                          "or lower --train-ratio if val ended up empty.")

    print("\nFitting scalers on pooled December TRAIN windows only...")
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
          "is in log1p-space, same as your original training runs — not real Bytes/s. "
          "The final November numbers below ARE converted correctly.")

    print("\nTraining on pooled December data...")
    model = train_model(
        model, train_graphs, val_graphs, target_scaler,
        epochs=args.epochs, lr=LR, weight_decay=WEIGHT_DECAY,
        patience=PATIENCE, grad_clip=GRAD_CLIP, batch_size=BATCH_SIZE,
    )

    print("\nEvaluating on pooled December validation windows (in-distribution check)...")
    dec_val_results = evaluate_detailed(model, val_graphs, target_scaler)
    print_results("DECEMBER VALIDATION (in-distribution)", dec_val_results)

    print(f"\nPreprocessing held-out November file: {args.november}")
    nov_raw = build_raw_windows(args.november, args.window_size)
    print(f"  {len(nov_raw)} window pairs")
    if not nov_raw:
        raise ValueError("No window pairs in the November file — check window_size vs file size.")
    nov_graphs = windows_to_graphs(nov_raw, node_scaler, edge_scaler, target_scaler)

    print("\nEvaluating on held-out November file (cross-period generalization)...")
    nov_results = evaluate_detailed(model, nov_graphs, target_scaler)
    print_results("NOVEMBER TEST (held-out time period)", nov_results)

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
        "trained_on": list(args.december),
        "tested_on": args.november,
        # No single ip_to_idx saved: each file gets its own at inference
        # time (see eval.py) — node indices are local bookkeeping, not
        # something the model's weights depend on.
    }, args.out)
    print("Done.")


def parse_args():
    p = argparse.ArgumentParser(
        description="Train on pooled December CSVs, evaluate on a held-out November CSV."
    )
    p.add_argument("--december", nargs="+", required=True,
                    help="Paths to one or more December CSVs (pooled training set)")
    p.add_argument("--november", required=True,
                    help="Path to the held-out November CSV (test set)")
    p.add_argument("--window-size", type=int, default=750)
    p.add_argument("--train-ratio", type=float, default=0.85,
                    help="Per-file time-based split of December windows into train/val")
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--out", default="trained_model_dec_pool.pt")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())