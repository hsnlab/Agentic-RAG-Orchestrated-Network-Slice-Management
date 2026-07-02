"""
evaluate_on_new_dataset.py

Zero-shot evaluation of an already-trained GraphSAGE checkpoint on a new,
unseen flow CSV (e.g. a CICDDoS2019 file). No retraining, no fitting of
new scalers, no edits to config.py — this is purely "load frozen model,
run inference on different data, report metrics."

Design notes:
- A fresh ip_to_idx is built for the new CSV (the new dataset's IPs won't
  overlap with the training IPs). This is fine: GraphSAGE's weights act
  on feature vectors and graph structure, not on which integer index an
  IP happens to get.
- node_scaler / edge_scaler / target_scaler are loaded from the checkpoint
  and only ever .transform()'d, never refit — that's what makes this a
  genuine generalization test rather than a new fit on new data.
- Loader auto-detects the CSV delimiter and strips whitespace from column
  headers, since CICDDoS2019's official CSVs are comma-separated (your
  pipeline's load_data() hard-codes ';') and often have leading spaces
  in header names.
- Metrics are reported with apply_expm1=True, i.e. real Bytes/s — your
  existing train_gnn.py reports log1p-space values by default, so don't
  directly compare these numbers against earlier tables unless those are
  recomputed the same way.

Usage:
    python evaluate_on_new_dataset.py /path/to/Syn.csv [trained_model.pt]
"""
import csv
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from preprocessing import (
    NUMERICAL_FEATURES,
    standardize_column_names, clean_data, remove_negatives, iqr_filter,
    filter_sparse_rows, impute_zeros, select_features, categorize_port,
    encode_protocol, apply_log1p_target,
)
from graph_builder import (
    build_ip_index, build_node_features, build_edges, build_edge_weights,
    build_node_targets, build_train_mask,
    apply_scaler, apply_edge_scaler, apply_target_scaler, inverse_target_scaler,
)
from train_gnn import GraphSAGEModel, compute_loss


# =========================
# FLEXIBLE LOADING (handles comma vs ';' and whitespace headers)
# =========================
def detect_separator(path, sample_lines=5):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        sample = "".join(f.readline() for _ in range(sample_lines))
    try:
        return csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t"]).delimiter
    except csv.Error:
        return ","


def preprocess_external(path, filter_outliers=True, fill_missing_features=True,
                         label_filter=None, label_col="Label"):
    """Mirrors preprocessing.preprocess(), but with a delimiter-flexible,
    whitespace-tolerant loader instead of the hard-coded ';' loader, plus
    an optional label filter (e.g. label_filter="BENIGN").

    The label filter is applied immediately after loading, BEFORE
    clean_data/remove_negatives/iqr_filter — in an attack-dominated file,
    those steps compute their statistics (e.g. IQR quartiles) against
    the whole file. Filtering first means those stats reflect only the
    subset you actually want to evaluate on, not the attack traffic
    that's about to be discarded anyway.
    """
    sep = detect_separator(path)
    df = pd.read_csv(path, sep=sep)
    df.columns = df.columns.str.strip()

    if label_filter is not None:
        if label_col not in df.columns:
            raise ValueError(
                f"Column '{label_col}' not found after stripping whitespace. "
                f"Available columns: {df.columns.tolist()}"
            )
        before = len(df)
        df = df[df[label_col].astype(str).str.strip().str.upper() == label_filter.upper()].copy()
        pct = 100 * len(df) / before if before else 0.0
        print(f"  Label filter '{label_filter}': kept {len(df)} / {before} rows ({pct:.2f}%)")

    df = standardize_column_names(df)

    if fill_missing_features:
        for col in NUMERICAL_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

    df = clean_data(df)
    if filter_outliers:
        df = remove_negatives(df)
        df = iqr_filter(df)
    df = filter_sparse_rows(df)
    df = impute_zeros(df)
    df = select_features(df)
    df = categorize_port(df)
    df = encode_protocol(df)
    df = apply_log1p_target(df, target_col="Flow Bytes/s")
    return df


# =========================
# CHECKPOINT
# =========================
def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = GraphSAGEModel(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=1,
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        use_batchnorm=cfg["use_batchnorm"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["node_scaler"], ckpt["edge_scaler"], ckpt["target_scaler"], ckpt["window_size"]


# =========================
# WINDOWING + GRAPH (scalers applied, never fit)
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


def window_to_graph_frozen(feature_df, target_df, ip_to_idx, node_scaler, edge_scaler, target_scaler):
    x = build_node_features(feature_df, ip_to_idx)
    edge_index, edge_attr = build_edges(feature_df, ip_to_idx)
    edge_weight = build_edge_weights(feature_df, ip_to_idx)
    mask = build_train_mask(feature_df, ip_to_idx)
    y = build_node_targets(target_df, ip_to_idx)

    x = apply_scaler(x, node_scaler)
    edge_attr = apply_edge_scaler(edge_attr, edge_scaler)
    y = apply_target_scaler(y, target_scaler)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                edge_weight=edge_weight, y=y, train_mask=mask,
                num_nodes=len(ip_to_idx))


# =========================
# EVALUATION
# =========================
@torch.no_grad()
def evaluate_zero_shot(model, graphs, target_scaler, clip_log1p=50.0):
    """
    clip_log1p: ceiling applied to predicted/true values in log1p space
    before exponentiating. If the model is fed features far outside its
    training distribution, its raw output can be enormous — exponentiating
    that overflows to inf/nan and destroys every other metric. Clipping
    keeps the Bytes/s metrics finite and reports how often it kicked in,
    which is itself a diagnostic: a high clip rate means the model isn't
    just "a bit off," it's producing nonsense on this data.
    """
    all_preds, all_true = [], []
    total_loss = 0.0

    for data in graphs:
        out = model(data.x, data.edge_index)
        total_loss += compute_loss(out, data.y, data.train_mask).item()
        all_preds.append(out[data.train_mask])
        all_true.append(data.y[data.train_mask])

    preds = torch.cat(all_preds)
    true = torch.cat(all_true)

    # Log1p-space metrics: just undo the StandardScaler, no expm1 yet.
    # These can never overflow, so they're the safest cross-dataset metric.
    pred_log1p = inverse_target_scaler(preds, target_scaler, apply_expm1=False)
    y_log1p = inverse_target_scaler(true, target_scaler, apply_expm1=False)

    mae_log1p = torch.mean(torch.abs(pred_log1p - y_log1p)).item()
    rmse_log1p = torch.sqrt(torch.mean((pred_log1p - y_log1p) ** 2)).item()

    frac_clipped_pred = (pred_log1p > clip_log1p).float().mean().item()
    frac_clipped_true = (y_log1p > clip_log1p).float().mean().item()

    pred_clipped = torch.clamp(pred_log1p, max=clip_log1p)
    y_clipped = torch.clamp(y_log1p, max=clip_log1p)

    # float64 before expm1 — extends the safe range, though clipping is
    # what actually prevents overflow for genuinely extreme predictions.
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
        "frac_clipped_pred": frac_clipped_pred, "frac_clipped_true": frac_clipped_true,
    }


# =========================
# MAIN
# =========================
def main(csv_path, checkpoint_path="trained_model.pt", label_filter=None):
    print(f"Loading checkpoint: {checkpoint_path}")
    model, node_scaler, edge_scaler, target_scaler, window_size = load_checkpoint(checkpoint_path)

    print(f"Preprocessing new dataset: {csv_path}")
    if label_filter:
        print(f"  Filtering to Label == '{label_filter}' only")
    df = preprocess_external(csv_path, label_filter=label_filter)
    print(f"  Shape after preprocessing: {df.shape}")

    print("Building fresh IP index for this dataset (no overlap with training IPs expected)...")
    ip_to_idx = build_ip_index(df)
    print(f"  Unique nodes: {len(ip_to_idx)}")

    pairs = make_window_pairs(df, window_size)
    print(f"  Window pairs (size={window_size}): {len(pairs)}")
    if not pairs:
        raise ValueError(
            "Not enough flows for even one window pair. "
            "The CSV may be too small for this window_size, or filtering "
            "removed too many rows — check df.shape above."
        )

    graphs = [
        window_to_graph_frozen(f, t, ip_to_idx, node_scaler, edge_scaler, target_scaler)
        for f, t in pairs
    ]

    max_abs_z = max(g.x.abs().max().item() for g in graphs)
    print(f"  Max |z-score| in node features (relative to training distribution): {max_abs_z:.1f}")
    if max_abs_z > 10:
        print("  -> Far outside anything seen in training. Treat results as a stress test, not a clean accuracy number.")

    print("\nRunning zero-shot evaluation (frozen weights, no training)...")
    r = evaluate_zero_shot(model, graphs, target_scaler)

    print("\n=== ZERO-SHOT RESULTS ON NEW DATASET ===")
    print(f"  Dataset:        {csv_path}")
    print(f"  Windows tested: {r['n_windows']}")
    print(f"  Loss (scaled):  {r['loss']:.4f}")
    print(f"\n  -- log1p-space (always finite, safest cross-dataset comparison) --")
    print(f"  MAE (log1p):    {r['mae_log1p']:.4f}")
    print(f"  RMSE (log1p):   {r['rmse_log1p']:.4f}")
    print(f"\n  -- Bytes/s (clipped at log1p={50.0:.0f} before expm1 to avoid overflow) --")
    print(f"  Predictions clipped: {100*r['frac_clipped_pred']:.2f}%  |  True values clipped: {100*r['frac_clipped_true']:.2f}%")
    print(f"  MAE:            {r['mae']:.2f} Bytes/s")
    print(f"  Median AE:      {r['median_ae']:.2f} Bytes/s  (robust to the clipped outliers above)")
    print(f"  RMSE:           {r['rmse']:.2f} Bytes/s")
    print(f"  R2:             {r['r2']:.3f}")
    print(f"  P95 error:      {r['p95']:.2f} Bytes/s")
    print(f"  Target mean:    {r['y_mean']:.2f} Bytes/s")
    if r["y_mean"] > 0:
        print(f"  MAE % of mean:  {100 * r['mae'] / r['y_mean']:.1f}%")
    if r["frac_clipped_pred"] > 0.01:
        print(f"\n  NOTE: {100*r['frac_clipped_pred']:.1f}% of predictions hit the clip ceiling — "
              f"the MAE/RMSE above understate how wrong those specific predictions are. "
              f"Look at MAE (log1p) and median AE for a less distorted picture.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python evaluate_on_new_dataset.py /path/to/new.csv [checkpoint.pt] [label_filter]")
        print("  label_filter: e.g. BENIGN — keep only rows whose Label column matches")
        print("  (case-insensitive). Omit to use every row in the file.")
        sys.exit(1)
    ckpt_path = sys.argv[2] if len(sys.argv) > 2 else "trained_model.pt"
    lbl_filter = sys.argv[3] if len(sys.argv) > 3 else None
    main(sys.argv[1], ckpt_path, lbl_filter)