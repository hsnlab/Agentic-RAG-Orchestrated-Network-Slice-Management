"""
train_mgae.py
=============
Trains the re-implemented NetFlow masked graph autoencoder
(benchmark_models.py) and saves it for predict_mgae.py - one of the
orchestrator's predictors (ORCH_PREDICTOR=mgae). Same windows, split,
target scaler and training recipe as benchmark.py's "netflow-mgae" method
(75 epochs, the best validation epoch kept); no LSTM.

Like the fused model it reads one window and has no per-IP weights, so it
predicts for any IPs.

    python train_mgae.py                         # VARIoT (gnn_config's CSV) -> outputs/mgae_model.pt
    python train_mgae.py --dataset 5g-nidd       # -> outputs/5g-nidd/mgae_model.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

import benchmark_models as bm
import datasets
from graph_builder import TARGET_COLS, node_feature_ranges
from train_gnn import get_device


def main():
    parser = argparse.ArgumentParser(description="Train the NetFlow masked graph autoencoder "
                                                 "for the orchestrator.")
    datasets.add_window_args(parser)
    parser.add_argument("--epochs", type=int, default=75, help="the paper's 75")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-path", default=None,
                        help="default: <the dataset's model folder>/mgae_model.pt (datasets.model_dir)")
    args = parser.parse_args()

    w = datasets.training_windows(args.dataset, args.data_path, args.window_size,
                                  args.horizon_seconds, args.stride)
    ts = w["target_scaler"]
    # The connection-feature columns are fixed here, from the training data,
    # and saved: live windows may lack some protocol one-hots.
    columns = bm.mgae_columns(w["frames"][0][0][0])
    train_h, val_h, test_h = (bm.mgae_graphs(gs, fs, w["ip_to_idx"], columns)
                              for gs, fs in zip((w["train"], w["val"], w["test"]), w["frames"]))
    device = get_device()
    model, best = bm.fit_mgae(train_h, val_h, args.seed, device, epochs=args.epochs)

    # Test score, as benchmark.py reports it (log1p, negatives clamped).
    p = np.maximum(bm.to_log1p(bm.mgae_predict(model, test_h, "reg_mask", device), ts), 0)
    y = bm.to_log1p(torch.cat([h["ip"].y[h["ip"].reg_mask] for h in test_h]), ts)
    print(f"NetFlow MGAE test: MAE (log1p) {np.abs(p - y).mean():.4f} over {len(y)} node-windows")

    save_path = Path(args.save_path or datasets.model_dir(args.dataset) / "mgae_model.pt")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "predictor": "mgae",
        "model_state": model.state_dict(),
        "model_config": {"conn_dim": train_h[0]["conn"].x.shape[1], "metadata": train_h[0].metadata()},
        "conn_columns": {"numeric": columns[0], "protocol": columns[1]},
        "node_scaler": w["node_scaler"], "edge_scaler": w["edge_scaler"], "target_scaler": ts,
        "target_cols": list(TARGET_COLS),
        "window_size": w["window_size"], "horizon_seconds": w["horizon_seconds"], "stride": w["stride"],
        "input_ranges": node_feature_ranges(w["train"], w["node_scaler"]),
        "best_val_mae_scaled": best, "seed": args.seed, "source": w["source"],
    }, save_path)
    print(f"Saved NetFlow MGAE to: {save_path}")


if __name__ == "__main__":
    main()
