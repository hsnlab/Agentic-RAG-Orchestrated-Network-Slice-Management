"""
predict_fused.py (Módosítva a szabványos 3GPP/GSMA flow paraméterekhez)
=====================================================================
"""

from __future__ import annotations

import argparse
import json
import numpy as np
import torch
import pandas as pd

import gnn_config
from network_traffic_model import load_model as load_lstm
from fusion import load_canonical_df, extract_context_at_indices
from graph_builder import window_to_graph, build_ip_index, inverse_target_scaler
from train_gnn import FusedGraphSAGEModel, get_device
from train_fused import build_lstm_series
from slice_labeling import SLICE_CLASSES
from pathlib import Path

# Célmezők metaadata a RAG / Slice generáláshoz
TARGET_METADATA = {
    "TotLen Fwd Pkts": {
        "key": "total_fwd_bytes",
        "unit": "bytes",
        "description": "Előre jelzett előre irányuló adatmennyiség (byte-okban kifejezve a CICFlowMeter konvenció szerint)."
    },
    "TotLen Bwd Pkts": {
        "key": "total_bwd_bytes",
        "unit": "bytes",
        "description": "Előre jelzett vissza irányuló (válasz) adatmennyiség byte-okban."
    },
    "Flow IAT Mean": {
        "key": "latency_proxy",
        "unit": "microseconds",
        "description": "Csomagok közötti átlagos időköz (Flow Inter-Arrival Time Mean) mint késleltetési proxy."
    },
    "Flow IAT Std": {
        "key": "jitter_proxy",
        "unit": "microseconds",
        "description": "Csomagok közötti időköz szórása (Jitter proxy, RFC 3550)."
    },
    "Pkt Len Mean": {
        "key": "packet_length_mean",
        "unit": "bytes",
        "description": "Átlagos csomaghossz a flow-ban."
    },
    "Pkt Len Std": {
        "key": "packet_length_std",
        "unit": "bytes",
        "description": "Csomaghossz szórása a flow-ban."
    },
    "Pkt Len Var": {
        "key": "packet_length_variance",
        "unit": "bytes^2",
        "description": "Csomaghossz varianciája a flow-ban."
    }
}

CLAMP_BOUNDS = {
    "TotLen Fwd Pkts": (0.0, 1e10),
    "TotLen Bwd Pkts": (0.0, 1e10),
    "Flow IAT Mean":   (0.0, 2_000_000_000.0),
    "Flow IAT Std":    (0.0, 2_000_000_000.0),
    "Pkt Len Mean":    (0.0, 65535.0),
    "Pkt Len Std":     (0.0, 65535.0),
    "Pkt Len Var":     (0.0, 65535.0 ** 2),
}

def _target_meta(col_name: str) -> dict:
    if col_name in TARGET_METADATA:
        return TARGET_METADATA[col_name]
    return {
        "key": "predicted_" + col_name.lower().replace(" ", "_").replace("/", "_"),
        "unit": "unknown",
        "description": f"Predicted {col_name}."
    }

SLICE_METADATA = {
    "URLLC": "Ultra-Reliable Low-Latency Communication - alacsony késleltetés és jitter (SST 2).",
    "eMBB": "Enhanced Mobile Broadband - nagy sávszélességű adatforgalom (SST 1).",
    "mMTC": "Massive Machine-Type Communication - tömeges IoT eszközök (SST 3)."
}

def load_fused_checkpoint(save_path: str, device):
    ckpt = torch.load(save_path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    has_slice_head = "num_slice_classes" in cfg
    num_slice_classes = cfg.get("num_slice_classes", len(SLICE_CLASSES))

    model = FusedGraphSAGEModel(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=cfg.get("out_channels", 1),
        lstm_context_dim=cfg["lstm_context_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        use_batchnorm=cfg["use_batchnorm"],
        fusion_mode=cfg["fusion_mode"],
        num_slice_classes=num_slice_classes,
    )

    state_dict = dict(ckpt["model_state"])
    if not has_slice_head:
        old_log_vars = state_dict.pop("log_vars", None)
        model.load_state_dict(state_dict, strict=False)
        if old_log_vars is not None:
            with torch.no_grad():
                model.log_vars[:old_log_vars.shape[0]] = old_log_vars
    else:
        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()
    slice_ready = has_slice_head and bool(ckpt.get("slice_trained", False))
    return model, ckpt, slice_ready

@torch.no_grad()
def predict(
    data_path: str = None,
    save_path: str = str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"),
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
):
    device = get_device()
    model, ckpt, slice_ready = load_fused_checkpoint(save_path, device)

    window_size     = ckpt["window_size"]
    horizon_seconds = ckpt["horizon_seconds"]
    lstm_checkpoint = ckpt["lstm_checkpoint"]
    lstm_lookback   = ckpt["lstm_lookback"]
    node_scaler     = ckpt["node_scaler"]
    edge_scaler     = ckpt["edge_scaler"]
    target_scaler   = ckpt["target_scaler"]
    target_cols     = ckpt.get("target_cols", ["TotLen Fwd Pkts", "TotLen Bwd Pkts", "Flow IAT Mean", "Flow IAT Std", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var"])

    df = load_canonical_df(data_path, filter_outliers=True, min_flows=window_size + 100)

    if len(df) < window_size:
        raise ValueError(f"Too few flows: {len(df)}, need at least {window_size}.")

    lstm_model = load_lstm(lstm_checkpoint, num_hidden=lstm_hidden, dropout=lstm_dropout)
    lstm_model.eval()
    for p in lstm_model.parameters():
        p.requires_grad = False
    lstm_model.to(device)

    series = build_lstm_series(df, lstm_checkpoint)
    feature_df = df.iloc[-window_size:]
    boundary = len(df)

    context = extract_context_at_indices(
        lstm_model, series, [boundary], lookback=lstm_lookback, device=device,
    )

    empty_target_df = feature_df.iloc[0:0]
    ip_to_idx = build_ip_index(feature_df)
    data, _, _, _ = window_to_graph(
        feature_df, empty_target_df, ip_to_idx,
        node_scaler=node_scaler, edge_scaler=edge_scaler, target_scaler=target_scaler,
        context_vec=context[0],
    )
    data = data.to(device)

    pred_scaled, slice_logits = model(data.x, data.edge_index, data.context, batch=None)

    if slice_ready:
        slice_classes = ckpt.get("slice_classes", SLICE_CLASSES)
        slice_probs = torch.softmax(slice_logits, dim=1).cpu()

    pred_real = inverse_target_scaler(pred_scaled.cpu(), target_scaler, apply_expm1=True)

    for i, col in enumerate(target_cols):
        lo, hi = CLAMP_BOUNDS.get(col, (0.0, None))
        if hi is not None:
            pred_real[:, i].clamp_(lo, hi)
        else:
            pred_real[:, i].clamp_(min=lo)

    idx_to_ip = {v: k for k, v in ip_to_idx.items()}
    mask = data.train_mask.cpu().numpy()
    metas = [_target_meta(col) for col in target_cols]

    predictions = []
    for node_idx in np.nonzero(mask)[0]:
        entry = {"ip": idx_to_ip[int(node_idx)]}
        for i, meta in enumerate(metas):
            entry[meta["key"]] = float(pred_real[node_idx, i])
        
        if slice_ready:
            probs = slice_probs[node_idx].numpy()
            top_idx = int(probs.argmax())
            entry["recommended_slice"] = slice_classes[top_idx]
            entry["slice_confidence"] = float(probs[top_idx])
            entry["slice_probabilities"] = {c: float(p) for c, p in zip(slice_classes, probs)}

        predictions.append(entry)

    result = {
        "horizon_seconds": horizon_seconds,
        "window_size": window_size,
        "targets": {meta["key"]: {"source_column": col_name, "unit": meta["unit"], "description": meta["description"]} for col_name, meta in zip(target_cols, metas)},
        "predictions": predictions,
    }

    if slice_ready:
        result["slice_classification"] = {
            "classes": slice_classes,
            "classes_meaning": SLICE_METADATA,
        }

    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference for network slicing.")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--save-path", default=str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"))
    parser.add_argument("--out", default=str(gnn_config.OUTPUT_DIR / "predictions.json"))
    args = parser.parse_args()

    result = predict(data_path=args.data_path, save_path=args.save_path)
    output = json.dumps(result, indent=2)
    print(output)

    if args.out:
        gnn_config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(output)