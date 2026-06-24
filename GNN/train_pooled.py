"""
train_pooled.py

Trains a fresh GraphSAGE model on POOLED windowed graphs from several
CSVs (any mix of files — same device population, different days,
different domains, whatever you pass in), then evaluates generalization
on one or more held-out CSVs.

Design notes:
- Training logic (model, loss, scaler type, hyperparameters) is kept
  identical to train_gnn.py so results are directly comparable. The
  only structural differences are multi-file pooling, per-file windowing,
  and the richer evaluation/reporting layer.
- Each input file is windowed SEPARATELY (own local ip_to_idx, own
  consecutive (feature_window_t, target_window_t+1) pairs), then pooled.
  Raw flow rows are never concatenated across files before windowing —
  that would pair a target window from one capture session with a
  feature window from a different one across the file boundary.
- Within each file, windows are split into train/val by time order
  BEFORE pooling (not a global shuffle), so validation stays "later in
  time" relative to training within each file's own timeline.
- node_scaler / edge_scaler / target_scaler (all StandardScaler, matching
  train_gnn.py) are fit on the POOLED training windows concatenated —
  better quantile estimates than fitting on one window of one file.
- Holdout file(s) are preprocessed and windowed the same way, then
  scaled with the scalers fit on the pooled training set (never refit)
  and evaluated with the trained model — a genuine train/test split.
- Reporting uses overflow-safe metrics: log1p-space MAE/RMSE (can't
  overflow, best for cross-run comparison) plus clipped Bytes/s metrics
  with clip-rate diagnostics.
- Holdout files are evaluated and reported BOTH individually and pooled,
  so a result dominated by one weird file is visible rather than averaged.
- Random seed is fixed (--seed, default 42) so two runs with the same
  arguments are actually comparable — without this, weight init and
  DataLoader shuffling alone produce different results every run.
- --domain-tags lets you label which files are which domain (e.g. "iot
  iot iot general") purely for REPORTING. Training is unaffected — still
  one shared model, one shared scaler set, pooled exactly as before.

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
import torch.nn.functional as F

from preprocessing import preprocess
from graph_builder import (
    build_ip_index, build_node_features, build_edges, build_edge_weights, build_node_targets, build_train_mask,
    fit_scaler, apply_scaler, fit_edge_scaler, apply_edge_scaler, fit_target_scaler, apply_target_scaler, inverse_target_scaler,
)
from train_gnn import GraphSAGEModel, train_model, get_device, compute_loss, evaluate_detailed, print_results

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


def split_windows(raw_windows, train_ratio=0.80):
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
