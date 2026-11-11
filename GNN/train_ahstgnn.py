"""
train_ahstgnn.py
================
Trains the adapted AHSTGNN (benchmark_models.py, the authors' gwnet) and
saves it for predict_ahstgnn.py - the orchestrator's alternative to the
fused GNN+LSTM (ORCH_PREDICTOR=ahstgnn). Same windows, split, scalers and
training recipe as benchmark.py's "ahstgnn" method; no LSTM.

Unlike the fused model, AHSTGNN is tied to the IPs it was trained on: its
adaptive graph learns one embedding per node. It only predicts for those
IPs, so train it on the network it will run on.

    python train_ahstgnn.py                          # gnn_config's CSV, train_fused.py's windows
    python train_ahstgnn.py --dataset 5g-nidd --save-path outputs/5g-nidd/ahstgnn_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import benchmark_models as bm
import datasets
import gnn_config
from fusion import load_canonical_df
from graph_builder import (TARGET_COLS, build_windowed_graphs_from_df, node_feature_ranges,
                           split_window_pairs)
from train_gnn import get_device


def history_flows(window_size, stride):
    """Flows one prediction reads: the newest window plus the earliest one
    the longest-lag branch reaches back to."""
    return window_size + stride * max(bm.AHSTGNN_LAGS) * (bm.AHSTGNN_SEQ_LEN - 1)


def main():
    parser = argparse.ArgumentParser(description="Train the adapted AHSTGNN for the orchestrator.")
    parser.add_argument("--dataset", choices=sorted(datasets.DATASETS), default=None,
                        help="A datasets.py entry (its CSV, filters and windowing). "
                             "Default: --data-path, or gnn_config's CSV.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--window-size", type=int, default=None, help="default: the dataset's, else 1500")
    parser.add_argument("--horizon-seconds", type=float, default=None, help="default: the dataset's, else 600")
    parser.add_argument("--stride", type=int, default=None, help="default: the dataset's, else 250")
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-path", default=str(gnn_config.OUTPUT_DIR / "ahstgnn_model.pt"))
    args = parser.parse_args()

    if args.dataset:
        d = datasets.get(args.dataset)
        df, _ = d.load()
        defaults = (d.window_size, d.horizon_seconds, d.stride)
        source = f"dataset {d.name}"
    else:
        df = load_canonical_df(args.data_path, filter_outliers=True)
        defaults = (1500, 600.0, 250)  # train_fused.py's
        source = args.data_path or str(gnn_config.DATA_PATH)
    window_size = args.window_size or defaults[0]
    horizon_seconds = args.horizon_seconds or defaults[1]
    stride = args.stride or defaults[2]
    print(f"=== AHSTGNN on {source}: window {window_size} flows, horizon {horizon_seconds:g} s, "
          f"stride {stride}")

    device = get_device()
    train_g, val_g, test_g, ip_to_idx, ns, es, ts = build_windowed_graphs_from_df(
        df, window_size=window_size, horizon_seconds=horizon_seconds, stride=stride)
    pairs, _, splits = split_window_pairs(df, window_size, horizon_seconds=horizon_seconds, stride=stride)
    frames = tuple([pairs[k] for k in sel] for sel in splits)

    c = bm.ahstgnn_cache(train_g, val_g, test_g, frames, ip_to_idx, ts)
    model, best = bm.fit_ahstgnn(c, len(train_g), len(val_g), args.seed, device, args.epochs,
                                 args.patience)

    # Test score, as benchmark.py reports it (served MAE on the nodes with a
    # target, log1p, negatives clamped like predict_ahstgnn.py does).
    n_tv = len(train_g) + len(val_g)
    test = torch.arange(n_tv, n_tv + len(test_g))
    pred = bm.ahstgnn_predict(model, c, test, device)
    reg = c["reg"][test]
    p = np.maximum(bm.to_log1p(pred[reg], ts), 0)
    y = bm.to_log1p(c["y"][test][reg], ts)
    print(f"AHSTGNN test: MAE (log1p) {np.abs(p - y).mean():.4f} over {int(reg.sum())} node-windows")

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "predictor": "ahstgnn",
        "model_state": model.state_dict(),
        "model_config": {"n_nodes": c["steps"].shape[2], "in_dim": c["steps"].shape[1],
                         "seq_len": bm.AHSTGNN_SEQ_LEN, "lags": list(bm.AHSTGNN_LAGS)},
        "adj": c["adj"],
        "ip_to_idx": ip_to_idx,
        "node_scaler": ns, "edge_scaler": es, "target_scaler": ts,
        "target_cols": list(TARGET_COLS),
        "window_size": window_size, "horizon_seconds": horizon_seconds, "stride": stride,
        "history_flows": history_flows(window_size, stride),
        "input_ranges": node_feature_ranges(train_g, ns),
        "best_val_mae_scaled": best, "seed": args.seed, "source": source,
    }, save_path)
    print(f"Saved AHSTGNN to: {save_path} ({len(ip_to_idx)} nodes; each prediction reads the newest "
          f"{history_flows(window_size, stride)} flows)")


if __name__ == "__main__":
    main()
