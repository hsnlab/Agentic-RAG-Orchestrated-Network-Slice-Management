"""
predict_ahstgnn.py
==================
Inference with a train_ahstgnn.py checkpoint. predict() returns the same
result as predict_fused.predict() - same keys, target names, units, clamps
and input check - so predict_fused.split_predictions() and the RAG chain
after it take either one unchanged.

Differences from the fused model:
  - It reads history: the newest window plus the windows `stride` flows
    apart before it, back to checkpoint["history_flows"] flows. With fewer
    flows the missing early windows are zeros, as at the start of training.
  - It only knows the IPs it was trained on (one learned embedding per
    node). Flows to or from any other IP are dropped before the windows are
    built, and those IPs get no prediction; the count is in the result.
  - No slice classification head (neither does the fused model's output
    reach the RAG with one: slice_classifier.py labels the files).

    python predict_ahstgnn.py --data-path some_flows.csv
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
from graph_builder import window_to_graph, inverse_target_scaler
from predict_fused import CLAMP_BOUNDS, _target_meta, check_input_ranges, split_predictions
from preprocessing import preprocess_df
from train_gnn import get_device

DEFAULT_SAVE_PATH = gnn_config.OUTPUT_DIR / "ahstgnn_model.pt"


def load_ahstgnn_checkpoint(save_path, device):
    ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
    if ckpt.get("predictor") != "ahstgnn":
        raise ValueError(f"'{save_path}' is not a train_ahstgnn.py checkpoint")
    cfg = ckpt["model_config"]
    if (cfg["seq_len"], tuple(cfg["lags"])) != (bm.AHSTGNN_SEQ_LEN, bm.AHSTGNN_LAGS):
        raise ValueError(f"'{save_path}' was trained with seq_len {cfg['seq_len']}, lags {cfg['lags']}; "
                         f"benchmark_models.py now uses {bm.AHSTGNN_SEQ_LEN}, {bm.AHSTGNN_LAGS}")
    model = bm.ahstgnn_network(device, cfg["n_nodes"], cfg["in_dim"], ckpt["adj"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(data_path: str = None, save_path: str = str(DEFAULT_SAVE_PATH),
            flows: pd.DataFrame = None, lstm_checkpoint: str = None):
    """flows: raw flow records in memory (the orchestrator's buffer), in the
    columns a CSV export has; else data_path / gnn_config's source.
    lstm_checkpoint is accepted for predict_fused.predict()'s signature and
    ignored - AHSTGNN has no LSTM."""
    device = get_device()
    model, ckpt = load_ahstgnn_checkpoint(save_path, device)
    window_size, stride = ckpt["window_size"], ckpt["stride"]
    horizon_seconds, history = ckpt["horizon_seconds"], ckpt["history_flows"]
    ip_to_idx = ckpt["ip_to_idx"]
    ns, es, ts = ckpt["node_scaler"], ckpt["edge_scaler"], ckpt["target_scaler"]
    target_cols = ckpt["target_cols"]

    if flows is not None:
        df = preprocess_df(flows, filter_outliers=True)
    else:
        df = load_canonical_df(data_path, filter_outliers=True, min_flows=history + 100)

    known = df["Source IP"].isin(ip_to_idx) & df["Destination IP"].isin(ip_to_idx)
    unknown_ips = sorted(set(df.loc[~known, "Source IP"]) | set(df.loc[~known, "Destination IP"])
                         - set(ip_to_idx))
    if unknown_ips:
        print(f"[predict_ahstgnn] {len(unknown_ips)} IPs were not in the training network - dropped "
              f"their {int((~known).sum())} of {len(df)} flows (no prediction for them).")
    df = df[known].reset_index(drop=True)
    df = df.iloc[-history:]
    if len(df) < window_size:
        raise ValueError(f"Only {len(df)} flows between known IPs, need at least {window_size} "
                         f"(window_size) to build one inference window.")

    # Windows ending at the newest flow and every `stride` flows before it,
    # oldest first - the steps the model saw `stride` flows apart in training.
    ends = [e for e in range(len(df), window_size - 1, -stride)][::-1]
    feats = [df.iloc[e - window_size:e] for e in ends]
    graphs = [window_to_graph(f, f.iloc[0:0], ip_to_idx, node_scaler=ns, edge_scaler=es,
                              target_scaler=ts)[0] for f in feats]
    steps = bm._ahstgnn_steps(graphs, [(f, None) for f in feats], ip_to_idx, ts)
    newest = graphs[-1]
    input_warnings = check_input_ranges(newest, ns, ckpt.get("input_ranges"))

    pred_scaled = bm.ahstgnn_forward(model, steps, torch.tensor([len(steps) - 1]), device)[0].cpu()
    pred_real = inverse_target_scaler(pred_scaled, ts, apply_expm1=True)
    for i, col in enumerate(target_cols):  # same clamps as predict_fused.py
        lo, hi = CLAMP_BOUNDS.get(col, (0.0, None))
        if hi is not None:
            pred_real[:, i].clamp_(lo, hi)
        else:
            pred_real[:, i].clamp_(min=lo)

    idx_to_ip = {v: k for k, v in ip_to_idx.items()}
    metas = [_target_meta(col) for col in target_cols]
    predictions = []
    for node_idx in np.nonzero(newest.train_mask.cpu().numpy())[0]:
        entry = {"ip": idx_to_ip[int(node_idx)]}
        for i, meta in enumerate(metas):
            entry[meta["key"]] = float(pred_real[node_idx, i])
        predictions.append(entry)

    print(f"\nAHSTGNN: predicted the next {horizon_seconds:g} seconds of "
          f"{', '.join(m['key'] for m in metas)} for {len(predictions)} nodes "
          f"({len(steps)} windows of history).")
    return {
        "horizon_seconds": horizon_seconds,
        "window_size": window_size,
        "targets": {m["key"]: {"source_column": col, "unit": m["unit"], "description": m["description"]}
                    for col, m in zip(target_cols, metas)},
        "predictions": predictions,
        "input_warnings": input_warnings,
        # Not in the RAG's files (split_predictions writes only the keys above).
        "predictor": "ahstgnn",
        "history_windows": len(steps),
        "unknown_ips": len(unknown_ips),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a trained AHSTGNN.")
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
