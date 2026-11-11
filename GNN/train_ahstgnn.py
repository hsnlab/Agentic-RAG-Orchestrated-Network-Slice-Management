"""
train_ahstgnn.py
================
Trains the adapted AHSTGNN (benchmark_models.py, the authors' gwnet) and
saves it for predict_ahstgnn.py - one of the orchestrator's predictors
(ORCH_PREDICTOR=ahstgnn). Same windows, split, scalers and training recipe
as benchmark.py's "ahstgnn" method; no LSTM.

Unlike the fused model, AHSTGNN is tied to the IPs it was trained on: its
adaptive graph learns one embedding per node. It only predicts for those
IPs, so train it on the network it will run on.

    python train_ahstgnn.py                      # VARIoT (gnn_config's CSV) -> outputs/ahstgnn_model.pt
    python train_ahstgnn.py --dataset 5g-nidd    # -> outputs/5g-nidd/ahstgnn_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import benchmark_models as bm
import datasets
from graph_builder import TARGET_COLS, node_feature_ranges
from train_gnn import get_device


def history_flows(window_size, stride):
    """Flows one prediction reads: the newest window plus the earliest one
    the longest-lag branch reaches back to."""
    return window_size + stride * max(bm.AHSTGNN_LAGS) * (bm.AHSTGNN_SEQ_LEN - 1)


def main():
    parser = argparse.ArgumentParser(description="Train the adapted AHSTGNN for the orchestrator.")
    datasets.add_window_args(parser)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-path", default=None,
                        help="default: <the dataset's model folder>/ahstgnn_model.pt (datasets.model_dir)")
    args = parser.parse_args()

    w = datasets.training_windows(args.dataset, args.data_path, args.window_size,
                                  args.horizon_seconds, args.stride)
    train_g, val_g, test_g, ts = w["train"], w["val"], w["test"], w["target_scaler"]
    device = get_device()

    c = bm.ahstgnn_cache(train_g, val_g, test_g, w["frames"], w["ip_to_idx"], ts)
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

    save_path = Path(args.save_path or datasets.model_dir(args.dataset) / "ahstgnn_model.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    flows = history_flows(w["window_size"], w["stride"])
    torch.save({
        "predictor": "ahstgnn",
        "model_state": model.state_dict(),
        "model_config": {"n_nodes": c["steps"].shape[2], "in_dim": c["steps"].shape[1],
                         "seq_len": bm.AHSTGNN_SEQ_LEN, "lags": list(bm.AHSTGNN_LAGS)},
        "adj": c["adj"],
        "ip_to_idx": w["ip_to_idx"],
        "node_scaler": w["node_scaler"], "edge_scaler": w["edge_scaler"], "target_scaler": ts,
        "target_cols": list(TARGET_COLS),
        "window_size": w["window_size"], "horizon_seconds": w["horizon_seconds"], "stride": w["stride"],
        "history_flows": flows,
        "input_ranges": node_feature_ranges(train_g, w["node_scaler"]),
        "best_val_mae_scaled": best, "seed": args.seed, "source": w["source"],
    }, save_path)
    print(f"Saved AHSTGNN to: {save_path} ({len(w['ip_to_idx'])} nodes; each prediction reads the "
          f"newest {flows} flows)")


if __name__ == "__main__":
    main()
