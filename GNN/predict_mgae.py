"""
predict_mgae.py
===============
Inference with a train_mgae.py checkpoint (the NetFlow masked graph
autoencoder). predict() returns the same result as predict_fused.predict()
- same keys, target names, units, clamps and input check - so
predict_fused.split_predictions() and the RAG chain after it take it
unchanged.

Like the fused model it reads only the newest window and builds the node
index from that window, so it predicts for any IPs. No slice head.

    python predict_mgae.py --data-path some_flows.csv
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

import benchmark_models as bm
import gnn_config
from fusion import load_canonical_df
from graph_builder import build_ip_index, inverse_target_scaler, window_to_graph
from predict_fused import check_input_ranges, format_result, split_predictions
from preprocessing import preprocess_df
from train_gnn import get_device

DEFAULT_SAVE_PATH = gnn_config.OUTPUT_DIR / "mgae_model.pt"


def load_mgae_checkpoint(save_path, device):
    ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
    if ckpt.get("predictor") != "mgae":
        raise ValueError(f"'{save_path}' is not a train_mgae.py checkpoint")
    cfg = ckpt["model_config"]
    model = bm.MaskedGraphAutoencoder(cfg["conn_dim"], cfg["metadata"])
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def predict(data_path: str = None, save_path: str = str(DEFAULT_SAVE_PATH),
            flows: pd.DataFrame = None, lstm_checkpoint: str = None):
    """flows: raw flow records in memory (the orchestrator's buffer), in the
    columns a CSV export has; else data_path / gnn_config's source.
    lstm_checkpoint is accepted for predict_fused.predict()'s signature and
    ignored - the MGAE has no LSTM."""
    device = get_device()
    model, ckpt = load_mgae_checkpoint(save_path, device)
    window_size, horizon_seconds = ckpt["window_size"], ckpt["horizon_seconds"]
    ns, es, ts = ckpt["node_scaler"], ckpt["edge_scaler"], ckpt["target_scaler"]
    cols = ckpt["conn_columns"]

    if flows is not None:
        df = preprocess_df(flows, filter_outliers=True)
    else:
        df = load_canonical_df(data_path, filter_outliers=True, min_flows=window_size + 100)
    if len(df) < window_size:
        raise ValueError(f"Only {len(df)} flows available, need at least {window_size} "
                         f"(window_size) to build one inference window.")

    feat = df.iloc[-window_size:]
    ip_to_idx = build_ip_index(feat)  # fresh per window, as in predict_fused.py
    g = window_to_graph(feat, feat.iloc[0:0], ip_to_idx, node_scaler=ns, edge_scaler=es,
                        target_scaler=ts)[0]
    input_warnings = check_input_ranges(g, ns, ckpt.get("input_ranges"))
    h = bm._mgae_graph(g, feat, feat.iloc[0:0], ip_to_idx, (cols["numeric"], cols["protocol"]))

    missing = [c for c in cols["protocol"] + cols["numeric"] if c not in feat.columns]
    pred_scaled = model(h.to(device))[0].cpu()
    pred_real = inverse_target_scaler(pred_scaled, ts, apply_expm1=True)
    result = format_result(pred_real, np.nonzero(g.train_mask.cpu().numpy())[0],
                           {v: k for k, v in ip_to_idx.items()}, ckpt["target_cols"], horizon_seconds,
                           window_size, input_warnings, predictor="mgae",
                           # e.g. a protocol the training data had and this window doesn't
                           missing_feature_columns=missing)
    print(f"\nNetFlow MGAE: predicted the next {horizon_seconds:g} seconds for "
          f"{len(result['predictions'])} nodes.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a trained NetFlow MGAE.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--save-path", default=str(DEFAULT_SAVE_PATH))
    parser.add_argument("--out", default=str(gnn_config.OUTPUT_DIR / "predictions.json"),
                        help="'' to only print")
    args = parser.parse_args()
    result = predict(data_path=args.data_path, save_path=args.save_path)
    output = json.dumps(result, indent=2)
    print(output)
    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
        split_predictions(result, gnn_config.OUTPUT_DIR / "jsonpredictions")
