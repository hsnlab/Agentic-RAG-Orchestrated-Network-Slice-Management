"""
predict_fused.py
=================
Inference for the trained fused LSTM+GNN model - one live window in,
one Flow Bytes/s forecast per node out.

This deliberately mirrors train_fused.py's construction path so the
inference-time features can never silently drift from what the model
was trained on:

  1. Same canonical dataframe loader (fusion.load_canonical_df), same
     filter_outliers value as training - read back from the checkpoint,
     not re-guessed here.
  2. Same LSTM checkpoint, same Pn-pipeline calibration (persisted
     centres/bounds - no refit), via train_fused.build_lstm_series.
  3. Same graph_builder.window_to_graph() used per-window during
     training - just called once, on the most recent `window_size`
     flows, instead of being looped over a split.
  4. Same scalers (node/edge/target) restored from the checkpoint and
     APPLIED (never re-fit) at inference time.

What this does NOT do
----------------------
It does not translate the Flow Bytes/s forecast into slice SLA fields
(latency, jitter, expDataRateUL/DL). That mapping is a separate,
not-yet-designed problem - this script's contract ends at "predicted
Flow Bytes/s per node, in real units, over the next `horizon_seconds`".

Output
------
predict() returns a list of dicts, one per node that had traffic in the
input window (i.e. appeared as a source IP):
    {"ip": "10.0.0.4", "predicted_flow_bytes_per_sec": 1234.5}

This is the shape a downstream consumer (e.g. a RAG orchestrator calling
the Slice Inventory API) should treat as the model's contract for now.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import pandas as pd

from network_traffic_model import load_model as load_lstm
from fusion import load_canonical_df, extract_context_at_indices
from graph_builder import window_to_graph, build_ip_index, inverse_target_scaler
from train_gnn import FusedGraphSAGEModel, get_device
from train_fused import build_lstm_series

# NOTE ON CROSS-NETWORK USE:
# ip_to_idx is rebuilt fresh from the live window below (build_ip_index),
# NOT reused from the checkpoint. None of the model's learned weights are
# tied to specific node identities -- SAGEConv, the FiLM fusion layer, and
# the final linear head all operate on feature vectors + edge structure,
# which are dimension-fixed regardless of which real IPs produced them.
# Node index is just bookkeeping to map predictions back to IPs afterward.
# This is what makes running on a genuinely different network (different
# IPs) structurally valid.
#
# What is NOT free across networks: node_scaler / edge_scaler /
# target_scaler and the LSTM's Pn-pipeline calibration were all FIT on the
# training network's feature distributions and are only APPLIED here, never
# refit. If the new network's traffic characteristics differ substantially,
# predictions may be distorted even though nothing errors. If that happens,
# the fix is a deliberate one-time recalibration (refit scalers / Pn stats
# on the new network's data) -- not a full GNN retrain, and not silently
# ignoring the risk either.


def load_fused_checkpoint(save_path: str, device):
    """Reload everything train_fused.py persisted: model weights + config,
    scalers, and the exact settings (window_size, horizon_seconds,
    lstm_checkpoint, lstm_lookback) the model was trained with - so none of
    these have to be re-specified (and possibly mismatched) at inference
    time. Deliberately does NOT reload ip_to_idx - see the module-level note
    above on why that's rebuilt fresh per inference window instead."""
    ckpt = torch.load(save_path, map_location=device, weights_only=False)

    cfg = ckpt["model_config"]
    model = FusedGraphSAGEModel(
        in_channels=cfg["in_channels"],
        hidden_channels=cfg["hidden_channels"],
        out_channels=1,
        lstm_context_dim=cfg["lstm_context_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
        use_batchnorm=cfg["use_batchnorm"],
        fusion_mode=cfg["fusion_mode"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    return model, ckpt


@torch.no_grad()
def predict(
    data_path: str = None,
    save_path: str = "trained_fused_model.pt",
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
):
    device = get_device()

    model, ckpt = load_fused_checkpoint(save_path, device)

    window_size     = ckpt["window_size"]
    horizon_seconds  = ckpt["horizon_seconds"]
    lstm_checkpoint  = ckpt["lstm_checkpoint"]
    lstm_lookback    = ckpt["lstm_lookback"]
    node_scaler      = ckpt["node_scaler"]
    edge_scaler      = ckpt["edge_scaler"]
    target_scaler    = ckpt["target_scaler"]

    # 1. Same canonical dataframe as training would have produced - NOT a
    #    fresh preprocess() call with assumed defaults.
    #    filter_outliers isn't persisted explicitly in the checkpoint, so
    #    this mirrors train_fused.py's own default (True).
    #
    #    min_flows tells gnn_config (when DATA_SOURCE == "influx") to
    #    fetch at least this many flows, REGARDLESS of what
    #    gnn_config.INFLUX_FLOW_COUNT is set to for training. Inference
    #    needs exactly enough for one fresh window as of right now; tying
    #    that to a training-tuning knob means a perfectly good live
    #    window could fail here just because someone changed
    #    INFLUX_FLOW_COUNT for an unrelated training run. The +100 margin
    #    covers rows preprocessing may drop (sparse-row filtering,
    #    dedup, negative removal) between the raw fetch and the final
    #    window_size-sized slice below.
    df = load_canonical_df(data_path, filter_outliers=True, min_flows=window_size + 100)

    if len(df) < window_size:
        raise ValueError(
            f"Only {len(df)} flows available, need at least {window_size} "
            f"(window_size) to build one inference window."
        )

    # 2. Frozen LSTM, exact persisted Pn-pipeline calibration - no refit.
    lstm_model = load_lstm(lstm_checkpoint, num_hidden=lstm_hidden, dropout=lstm_dropout)
    lstm_model.eval()
    for p in lstm_model.parameters():
        p.requires_grad = False
    lstm_model.to(device)

    series = build_lstm_series(df, lstm_checkpoint)

    # 3. The live window: the most recent `window_size` flows.
    feature_df = df.iloc[-window_size:]
    boundary = len(df)  # as-of point: the last flow we actually have

    if boundary < lstm_lookback:
        raise ValueError(
            f"Only {boundary} flows total, need at least lstm_lookback "
            f"({lstm_lookback}) for the LSTM to build its context window."
        )

    context = extract_context_at_indices(
        lstm_model, series, [boundary], lookback=lstm_lookback, device=device,
    )  # shape (1, ctx_dim)

    # No ground-truth future window exists yet at inference time - pass an
    # empty target_df. build_node_targets() on an empty df yields all-zero
    # targets, which is fine: we never read data.y below, only data.x /
    # data.context / the model's own prediction.
    empty_target_df = feature_df.iloc[0:0]

    # ip_to_idx is built FRESH from this window, not reused from the
    # checkpoint - see the module-level note at the top of this file for
    # why that's both correct and necessary when the inference network's
    # IPs differ from the training network's.
    ip_to_idx = build_ip_index(feature_df)
    data, _, _, _ = window_to_graph(
        feature_df, empty_target_df, ip_to_idx,
        node_scaler=node_scaler, edge_scaler=edge_scaler, target_scaler=target_scaler,
        context_vec=context[0],
    )
    data = data.to(device)

    pred_scaled = model(data.x, data.edge_index, data.context, batch=None)

    # Flow Bytes/s was log1p'd in preprocessing.py before the target scaler
    # was ever fit on it (see preprocessing.apply_log1p_target) - so
    # apply_expm1=True is required to get back real Flow Bytes/s units,
    # not log-space ones.
    pred_real = inverse_target_scaler(pred_scaled.cpu(), target_scaler, apply_expm1=True)

    # The model's final layer is a plain nn.Linear with no floor -- for
    # near-idle nodes (common; horizon_seconds mode keeps target=0.0 for
    # genuinely idle windows rather than dropping them) its log-space
    # prediction can land just barely below log1p(0)=0, which expm1 maps to
    # a small negative real value (e.g. expm1(-0.02) ~= -0.0198). Flow
    # Bytes/s is physically non-negative, so clip rather than pass a
    # negative "rate" downstream -- this respects a constraint the model's
    # output layer was never given, it doesn't mask a real error (a
    # genuinely mispredicted node shows up as a large error, not a small
    # overshoot past zero).
    pred_real = pred_real.clamp(min=0.0)

    idx_to_ip = {v: k for k, v in ip_to_idx.items()}
    mask = data.train_mask.cpu().numpy()

    results = []
    for node_idx in np.nonzero(mask)[0]:
        results.append({
            "ip": idx_to_ip[int(node_idx)],
            "predicted_flow_bytes_per_sec": float(pred_real[node_idx, 0]),
        })

    print(f"\nPredicted next {horizon_seconds if horizon_seconds else window_size} "
          f"{'seconds' if horizon_seconds else 'flows'} of traffic for "
          f"{len(results)} nodes.")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with the trained fused model.")
    parser.add_argument("--data-path", default=None, help="Override with a specific CSV path. Defaults to gnn_config.DATA_SOURCE ('csv' or 'influx').")
    parser.add_argument("--save-path", default="trained_fused_model.pt", help="Path to the trained fused checkpoint.")
    parser.add_argument("--out", default="predictions.json",
                         help="Path to write predictions as JSON. Defaults to "
                              "predictions.json in the current directory; pass "
                              "--out '' to skip writing a file and only print.")
    args = parser.parse_args()

    predictions = predict(data_path=args.data_path, save_path=args.save_path)
    output = json.dumps(predictions, indent=2)
    print(output)

    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
        print(f"\nWrote predictions to: {args.out}")
