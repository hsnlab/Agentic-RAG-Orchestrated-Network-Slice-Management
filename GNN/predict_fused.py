"""
predict_fused.py
=================
Inference for the trained fused LSTM+GNN model - one live window in,
per-node forecasts of the seven traffic-shape targets in
preprocessing.TARGET_COLUMNS out (forward/backward byte volume, latency
proxy, jitter proxy, and packet-length mean/std/variance).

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

Output
------
predict() returns a dict, not a bare list - shaped for a downstream RAG
system to consume without already knowing what "Flow IAT Std" (or any
other raw column name) means:

    {
        "horizon_seconds": 600.0,
        "window_size": 750,
        "targets": {
            "total_fwd_bytes": {
                "source_column": "TotLen Fwd Pkts",
                "unit": "bytes",
                "description": "Predicted total bytes carried in the "
                                "forward direction over the forecast "
                                "horizon ..."
            },
            "total_bwd_bytes": {
                "source_column": "TotLen Bwd Pkts",
                "unit": "bytes",
                "description": "Predicted total bytes carried in the "
                                "backward (reply) direction ..."
            },
            "latency_proxy": {
                "source_column": "Flow IAT Mean",
                "unit": "same units as the raw capture column (microseconds, "
                        "per CICFlowMeter convention)",
                "description": "Flow-level latency proxy: mean time between "
                                "packets in the flow. This dataset has no "
                                "true end-to-end delay measurement ..."
            },
            "jitter_proxy": {
                "source_column": "Flow IAT Std",
                "unit": "...",
                "description": "Flow-level jitter: standard deviation of "
                                "inter-arrival time (RFC 3550's definition "
                                "of jitter is exactly this) ..."
            },
            "packet_length_mean": {
                "source_column": "Pkt Len Mean",
                "unit": "bytes",
                "description": "Predicted mean packet length within the flow ..."
            },
            "packet_length_std": {
                "source_column": "Pkt Len Std",
                "unit": "bytes",
                "description": "Predicted standard deviation of packet "
                                "length within the flow ..."
            },
            "packet_length_variance": {
                "source_column": "Pkt Len Var",
                "unit": "bytes^2",
                "description": "Predicted variance of packet length within "
                                "the flow ..."
            }
        },
        "predictions": [
            {
                "ip": "10.0.0.4",
                "total_fwd_bytes": 18234.5,
                "total_bwd_bytes": 9021.2,
                "latency_proxy": 987.6,
                "jitter_proxy": 321.0,
                "packet_length_mean": 88.3,
                "packet_length_std": 41.7,
                "packet_length_variance": 1739.2
            },
            ...
        ]
    }

If the loaded checkpoint's slice classification head was actually trained
(see load_fused_checkpoint's slice_ready return value), the result also
gets a top-level "slice_classification" block (classes + meanings, same
self-describing pattern as "targets") and each "predictions" entry gains
"recommended_slice" (str), "slice_confidence" (float, 0-1), and
"slice_probabilities" (dict of class -> probability). Omitted entirely -
not present as null/empty - for checkpoints without a trained slice head,
so a RAG system can just check for the key's presence.

The result also carries "input_warnings": one entry per node feature of
the live window that falls outside the training range for more than a
quarter of its nodes (check_input_ranges) - typically wrong units or a
different feature definition in the live source, e.g. an ns-3 export.
[] means the window looks like training data; null means the checkpoint
predates stored ranges. Non-empty -> treat every prediction as unreliable.
It is in the returned dict / predictions.json and printed, but NOT in the
per-IP jsonpredictions files the RAG reads - see split_predictions.

The "targets" block is written once and describes every field that
appears in each "predictions" entry - a RAG system (or anyone reading
this JSON cold) can look up what a field means, its unit, and which raw
column it came from, instead of the field name being the only clue.
Field names are declared by TARGET_METADATA below (keyed by
preprocessing.TARGET_COLUMNS' raw column names) - any target column not
listed there falls back to a generic slugified key so this doesn't
silently break if TARGET_COLUMNS changes without this file being updated
in step.

Flow IAT Mean/Std are flow-level interarrival-time proxies for
latency/jitter, not measured end-to-end delay - see the "targets" block's
own descriptions (and preprocessing.TARGET_COLUMNS) for why. "TotLen Fwd
Pkts" / "TotLen Bwd Pkts" are CICFlowMeter's (slightly misleading) names
for total BYTES per direction, not a packet count - despite "Pkts" in the
name, the values (and the TARGET_METADATA unit below) are bytes; see
preprocessing.TARGET_COLUMNS's own docstring. This script does not
convert units, only inverse-transforms the model's log1p/scaled output
back to the same units the target was built from.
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
from graph_builder import (
    window_to_graph, build_ip_index, inverse_target_scaler,
    NODE_FEATURE_COLS_SRC, NODE_FEATURE_COLS_DST, EDGE_FEATURE_COLS,
)
from preprocessing import LOG1P_COLUMNS, preprocess_df
from train_gnn import FusedGraphSAGEModel, get_device
from train_fused import build_lstm_series
from slice_labeling import SLICE_CLASSES
from pathlib import Path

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


# Semantic metadata for known target columns, keyed by the raw column name
# in preprocessing.TARGET_COLUMNS. This is what makes the JSON handed to a
# downstream consumer (e.g. a RAG system) self-describing - "jitter_proxy"
# means something on its own, "predicted_flow_iat_std" doesn't unless the
# reader already knows this codebase's column-naming conventions.
TARGET_METADATA = {
    "TotLen Fwd Pkts": {
        "key": "total_fwd_bytes",
        "unit": "bytes",
        "description": (
            "Predicted total bytes carried in the forward direction "
            "(originator -> responder) over the forecast horizon. Despite "
            "the raw column's name (a CICFlowMeter naming quirk - \"TotLen\" "
            "= total length in bytes, not a packet count), this is a byte "
            "volume, not a count of packets."
        ),
    },
    "TotLen Bwd Pkts": {
        "key": "total_bwd_bytes",
        "unit": "bytes",
        "description": (
            "Predicted total bytes carried in the backward direction "
            "(responder -> originator, i.e. the reply traffic) over the "
            "forecast horizon. Same \"TotLen\" naming quirk as "
            "total_fwd_bytes - this is bytes, not a packet count."
        ),
    },
    "Flow IAT Mean": {
        "key": "latency_proxy",
        "unit": "same units as the raw capture column (microseconds, per CICFlowMeter convention)",
        "description": (
            "Flow-level latency proxy: mean time between packets in the flow. "
            "This is flow-level capture data, not active RTT/one-way-delay "
            "probing, so there is no true end-to-end latency measurement - "
            "treat this as a relative/comparative signal, not a calibrated "
            "network delay."
        ),
    },
    "Flow IAT Std": {
        "key": "jitter_proxy",
        "unit": "same units as the raw capture column (microseconds, per CICFlowMeter convention)",
        "description": (
            "Flow-level jitter: standard deviation of inter-arrival time. "
            "RFC 3550 defines jitter as exactly this - the variation in "
            "packet spacing."
        ),
    },
    "Pkt Len Mean": {
        "key": "packet_length_mean",
        "unit": "bytes",
        "description": (
            "Predicted mean packet length across all packets (both "
            "directions) in the flow - a traffic-shape signal distinct from "
            "total volume (total_fwd_bytes/total_bwd_bytes): a flow can move "
            "the same total bytes as many small packets or few large ones, "
            "and this is what tells those apart."
        ),
    },
    "Pkt Len Std": {
        "key": "packet_length_std",
        "unit": "bytes",
        "description": (
            "Predicted standard deviation of packet length within the flow "
            "- how uniform or variable packet sizes are (e.g. a mix of "
            "small control packets and large bulk-data packets shows up as "
            "high std; a stream of near-identical-size packets as low std)."
        ),
    },
    "Pkt Len Var": {
        "key": "packet_length_variance",
        "unit": "bytes^2",
        "description": (
            "Predicted variance of packet length within the flow - the "
            "square of packet_length_std. Predicted by a separate model "
            "output rather than derived from packet_length_std, so the two "
            "are not guaranteed to be numerically exact squares of each "
            "other; treat small discrepancies between them as prediction "
            "noise, not an error."
        ),
    },
}


# Sanity clamp bounds (min, max) applied to inverse-transformed real-unit
# predictions, keyed by raw target column name - see the clamp block in
# predict() for why a floor is needed at all (log-space predictions just
# under log1p(0) expm1 to small negative reals) and why the ceiling exists
# (guard against a wildly-off log-space prediction blowing up under expm1,
# not to encode a "real" physical maximum). Every current target is
# physically non-negative, hence min=0.0 across the board. Missing from
# this dict -> (0.0, None) fallback in predict() (floor only, no ceiling)
# so a future TARGET_COLUMNS addition doesn't KeyError here even before
# someone adds a bespoke bound for it.
CLAMP_BOUNDS = {
    "TotLen Fwd Pkts": (0.0, 1e10),           # total bytes/window - generous cap
    "TotLen Bwd Pkts": (0.0, 1e10),
    "Flow IAT Mean":   (0.0, 2_000_000_000.0),  # microseconds (~33 min)
    "Flow IAT Std":    (0.0, 2_000_000_000.0),
    "Pkt Len Mean":    (0.0, 65535.0),         # bytes - max IP packet size
    "Pkt Len Std":     (0.0, 65535.0),
    "Pkt Len Var":     (0.0, 65535.0 ** 2),    # bytes^2
}


def _target_meta(col_name: str) -> dict:
    """Metadata for one target column. Falls back to a generic slugified
    key + no description for any column not in TARGET_METADATA, so this
    doesn't silently break if preprocessing.TARGET_COLUMNS ever changes
    without this table being updated in step."""
    if col_name in TARGET_METADATA:
        return TARGET_METADATA[col_name]
    return {
        "key": "predicted_" + col_name.lower().replace(" ", "_").replace("/", "_"),
        "unit": "unknown - same units as the raw capture column",
        "description": f"Predicted {col_name} (no curated description available - "
                        f"add an entry to TARGET_METADATA in predict_fused.py).",
    }


# Same self-describing-JSON purpose as TARGET_METADATA above, but for the
# slice classification head's output classes - see slice_labeling.py for
# how these are derived from training data.
SLICE_METADATA = {
    "URLLC": "Ultra-Reliable Low-Latency Communication - safety/control-critical "
             "traffic needing minimal delay and jitter (e.g. actuators, locks, alarms).",
    "eMBB": "Enhanced Mobile Broadband - high-throughput traffic such as video/camera streams.",
    "mMTC": "Massive Machine-Type Communication - large numbers of low-rate, "
            "delay-tolerant devices such as sensors and telemetry.",
}


# A live window counts as out of distribution for a feature when more than
# this share of its active nodes falls outside the training range - a
# systematic shift (wrong units, a different feature definition), not the
# odd outlier node.
INPUT_OUT_OF_RANGE_SHARE = 0.25


def check_input_ranges(data, node_scaler, ranges) -> list[dict] | None:
    """
    Compare this window's node features with the training ranges stored in
    the checkpoint (graph_builder.node_feature_ranges). Returns one entry per
    feature where more than INPUT_OUT_OF_RANGE_SHARE of the active nodes
    fall outside the training range - [] when none do, None when the
    checkpoint predates stored ranges. Values are reported in the raw
    column's units (log1p undone), e.g. microseconds for Flow IAT Mean.
    Inputs this far off make every prediction for the window unreliable.
    """
    if ranges is None:
        print("[predict_fused] checkpoint has no stored input ranges - input check "
              "skipped (retrain with train_fused.py to enable it).")
        return None
    x = data.x[data.train_mask].cpu().numpy().astype(np.float64) * node_scaler.scale_ + node_scaler.mean_
    low, high = np.asarray(ranges["low"]), np.asarray(ranges["high"])
    # Values sitting exactly on a bound - e.g. the zeros of nodes that are
    # never a destination, where the training range starts at 0 - come back
    # from the float32 scaling a few float32 steps below or above it, by an
    # amount that depends on library versions (all of them were flagged
    # under the Python 3.11 container's pins). The tolerance is a few float32
    # steps of the numbers involved - far below any real shift, e.g. seconds
    # instead of microseconds.
    ulps = 16 * np.finfo(np.float32).eps * np.abs(node_scaler.mean_)
    share_outside = ((x < low - ulps - 16 * np.finfo(np.float32).eps * np.abs(low))
                     | (x > high + ulps + 16 * np.finfo(np.float32).eps * np.abs(high))).mean(axis=0)

    warnings = []
    for i, name in enumerate(ranges["features"]):
        if share_outside[i] <= INPUT_OUT_OF_RANGE_SHARE:
            continue
        column = name.split(" ", 1)[1]  # "src Flow IAT Mean" -> "Flow IAT Mean"
        to_raw = np.expm1 if column in LOG1P_COLUMNS else (lambda v: v)
        entry = {
            "feature": name,
            "share_of_nodes_outside": round(float(share_outside[i]), 3),
            "live_median": float(to_raw(np.median(x[:, i]))),
            "training_range": [float(to_raw(low[i])), float(to_raw(high[i]))],
        }
        warnings.append(entry)
        print(f"[predict_fused] WARNING: '{name}' is outside the training range for "
              f"{entry['share_of_nodes_outside']:.0%} of nodes (median {entry['live_median']:.4g}, "
              f"training {entry['training_range'][0]:.4g} to {entry['training_range'][1]:.4g}) "
              f"- check the live source's units and feature definitions.")
    return warnings


def load_fused_checkpoint(save_path: str, device):
    """Reload everything train_fused.py persisted: model weights + config,
    scalers, and the exact settings (window_size, horizon_seconds,
    lstm_checkpoint, lstm_lookback) the model was trained with - so none of
    these have to be re-specified (and possibly mismatched) at inference
    time. Deliberately does NOT reload ip_to_idx - see the module-level note
    above on why that's rebuilt fresh per inference window instead.

    Returns (model, ckpt, slice_ready):
      slice_ready - True only if this checkpoint both HAS a slice
      classification head AND was actually trained with slice-labeled
      data (ckpt["slice_trained"], set by train_fused.py - see its
      run_fused_training docstring note on why "the layer exists" and
      "the layer learned something" aren't the same thing). predict()
      below only includes slice fields in its output when this is True,
      so an untrained/meaningless slice_head never silently reaches the
      RAG looking like a real recommendation.
    """
    ckpt = torch.load(save_path, map_location=device, weights_only=False)

    cfg = ckpt["model_config"]
    has_slice_head = "num_slice_classes" in cfg
    num_slice_classes = cfg.get("num_slice_classes", len(SLICE_CLASSES))

    # out_channels defaults to 1 for checkpoints saved before multi-target
    # (Bytes/s + latency/jitter proxies) support was added - keeps old
    # single-target checkpoints loadable without a re-train.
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
        # Checkpoint predates the slice classification head: state_dict has
        # no slice_head.* keys at all (fine with strict=False - they're
        # simply "missing", left at their random init), but its log_vars
        # was saved at length out_channels (e.g. 3), while the model built
        # just above always allocates out_channels+1 (4) now. A straight
        # load_state_dict would crash on that size mismatch even with
        # strict=False (which only tolerates missing/extra KEYS, not a
        # shape mismatch on a key both sides have) - so log_vars is handled
        # by hand: old regression weights go into the new tensor's first 3
        # slots, the new 4th (classification) slot keeps its zero-init
        # default.
        old_log_vars = state_dict.pop("log_vars", None)
        model.load_state_dict(state_dict, strict=False)
        if old_log_vars is not None:
            with torch.no_grad():
                model.log_vars[:old_log_vars.shape[0]] = old_log_vars
        print(f"[predict_fused] '{save_path}' predates slice classification - "
              f"loaded regression weights only; no slice recommendations will "
              f"be produced. Re-train with the current train_fused.py for "
              f"slice output.")
    else:
        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    slice_ready = has_slice_head and bool(ckpt.get("slice_trained", False))
    if has_slice_head and not slice_ready:
        print(f"[predict_fused] '{save_path}' has a slice head but "
              f"ckpt['slice_trained'] is False (no slice-labeled nodes were "
              f"seen during training - see train_fused.py's warning at "
              f"training time) - suppressing slice output rather than "
              f"returning untrained predictions.")

    return model, ckpt, slice_ready


@torch.no_grad()
def predict(
    data_path: str = None,
    save_path: str = str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"),
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    lstm_checkpoint: str = None,
    flows: pd.DataFrame = None,
):
    """lstm_checkpoint overrides the LSTM weights path stored in the fused
    checkpoint - that one is absolute on the training machine (e.g. a
    Windows path), which doesn't exist inside a container.

    flows: raw flow records already in memory (e.g. the orchestrator's
    buffer), in the same columns a CSV export has. Used instead of
    data_path / gnn_config's source, and preprocessed exactly like them."""
    device = get_device()

    model, ckpt, slice_ready = load_fused_checkpoint(save_path, device)

    window_size     = ckpt["window_size"]
    horizon_seconds  = ckpt["horizon_seconds"]
    explicit_lstm    = lstm_checkpoint
    lstm_checkpoint  = lstm_checkpoint or ckpt["lstm_checkpoint"]
    lstm_lookback    = ckpt["lstm_lookback"]
    node_scaler      = ckpt["node_scaler"]
    edge_scaler      = ckpt["edge_scaler"]
    target_scaler    = ckpt["target_scaler"]
    # Falls back to single-target Flow Bytes/s for checkpoints saved before
    # latency/jitter proxies were added.
    target_cols      = ckpt.get("target_cols", ["Flow Bytes/s"])

    # Checkpoints from before the Active/Idle features were dropped expect
    # more node/edge features than graph_builder builds now - fail with the
    # fix instead of deep inside the scaler.
    n_node = len(NODE_FEATURE_COLS_SRC) + len(NODE_FEATURE_COLS_DST)
    if (node_scaler.n_features_in_, edge_scaler.n_features_in_) != (n_node, len(EDGE_FEATURE_COLS)):
        raise ValueError(
            f"'{save_path}' was trained on {node_scaler.n_features_in_} node / "
            f"{edge_scaler.n_features_in_} edge features, but graph_builder now builds "
            f"{n_node} / {len(EDGE_FEATURE_COLS)} (the broken Active/Idle columns were "
            f"dropped) - retrain it with train_fused.py."
        )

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
    if flows is not None:
        df = preprocess_df(flows, filter_outliers=True)
    else:
        df = load_canonical_df(data_path, filter_outliers=True, min_flows=window_size + 100)

    if len(df) < window_size:
        raise ValueError(
            f"Only {len(df)} flows available, need at least {window_size} "
            f"(window_size) to build one inference window."
        )

    # 2. Frozen LSTM, exact persisted Pn-pipeline calibration - no refit.
    # An LSTM passed in (--lstm-checkpoint, ORCH_LSTM_CHECKPOINT) wins:
    # every dataset's LSTM is named lstm_weights.pt (datasets.py), so the
    # file of that name in OUTPUT_DIR may belong to another dataset. Without
    # one, OUTPUT_DIR/<the stored file name>, else the stored path itself
    # (absolute on the training machine).
    local_lstm_path = gnn_config.OUTPUT_DIR / Path(ckpt["lstm_checkpoint"]).name
    if explicit_lstm and Path(explicit_lstm).exists():
        target_lstm_path = str(explicit_lstm)
    else:
        target_lstm_path = str(local_lstm_path if local_lstm_path.exists() else lstm_checkpoint)

    lstm_model = load_lstm(target_lstm_path, num_hidden=lstm_hidden, dropout=lstm_dropout)
    lstm_model.eval()
    for p in lstm_model.parameters():
        p.requires_grad = False
    lstm_model.to(device)

    series = build_lstm_series(df, target_lstm_path)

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
    input_warnings = check_input_ranges(data, node_scaler, ckpt.get("input_ranges"))
    data = data.to(device)

    pred_scaled, slice_logits = model(data.x, data.edge_index, data.context, batch=None)

    if slice_ready:
        slice_classes = ckpt.get("slice_classes", SLICE_CLASSES)
        slice_probs = torch.softmax(slice_logits, dim=1).cpu()
        slice_pred_idx = slice_probs.argmax(dim=1)

    # All target_cols were log1p'd in preprocessing.py before the target
    # scaler was ever fit on them (see preprocessing.apply_log1p_target,
    # which now runs over the full TARGET_COLUMNS list) - so
    # apply_expm1=True is required for every column here to get back real
    # units, not log-space ones. This is a single call across all columns
    # because they share one target_scaler/log1p transform, not one call
    # per target.
    pred_real = inverse_target_scaler(pred_scaled.cpu(), target_scaler, apply_expm1=True)
    
    
    # The model's final layer is a plain nn.Linear with no floor -- for
    # near-idle nodes (common; horizon_seconds mode keeps target=0.0 for
    # genuinely idle windows rather than dropping them) its log-space
    # prediction can land just barely below log1p(0)=0, which expm1 maps to
    # a small negative real value (e.g. expm1(-0.02) ~= -0.0198). Every
    # current target (byte volumes, IAT-based latency/jitter proxies,
    # packet-length mean/std/variance) is physically non-negative, so clip
    # rather than pass a negative value downstream for any of them -- this
    # respects a constraint the model's output layer was never given, it
    # doesn't mask a real error (a genuinely mispredicted node shows up as
    # a large error, not a small overshoot past zero).
    #
    # Driven by target_cols (this checkpoint's actual saved column order),
    # not fixed indices -- with 7 targets now instead of 3, hardcoding
    # pred_real[:, 0]/[:, 1]/[:, 2] would silently clamp the wrong columns
    # (or leave the last 4 unclamped entirely) the moment TARGET_COLUMNS
    # changes again.
    for i, col in enumerate(target_cols):
        lo, hi = CLAMP_BOUNDS.get(col, (0.0, None))
        if hi is not None:
            pred_real[:, i].clamp_(lo, hi)
        else:
            pred_real[:, i].clamp_(min=lo)

    idx_to_ip = {v: k for k, v in ip_to_idx.items()}
    mask = data.train_mask.cpu().numpy()

    # Resolve each target column's semantic key/unit/description once
    # (not per-node) - see TARGET_METADATA above.
    metas = [_target_meta(col) for col in target_cols]

    predictions = []

    for node_idx in np.nonzero(mask)[0]:

        entry = {
            "ip": idx_to_ip[int(node_idx)]
        }

        for i, meta in enumerate(metas):
            entry[meta["key"]] = float(
                pred_real[node_idx, i]
            )

        predictions.append(entry)

    result = {
        "horizon_seconds": horizon_seconds,
        "window_size": window_size,
        # One entry per field that appears in every "predictions" row below -
        # lets a downstream consumer (e.g. a RAG system) look up what a
        # field means, its unit, and which raw column it came from, without
        # already knowing this codebase's naming conventions.
        "targets": {
            meta["key"]: {
                "source_column": col_name,
                "unit": meta["unit"],
                "description": meta["description"],
            }
            for col_name, meta in zip(target_cols, metas)
        },
        "predictions": predictions,
        # Features of this window that look nothing like the training data
        # (check_input_ranges): [] = all fine, None = checkpoint too old to check.
        "input_warnings": input_warnings,
    }

    if slice_ready:
        result["slice_classification"] = {
            "classes": slice_classes,
            "description": (
                "Recommended 3GPP-style network slice per node, predicted by "
                "the same fused model from live traffic features - not "
                "looked up from any ground-truth label (none exists at "
                "inference time; training labels came from "
                "slice_labeling.py's device-type + clustering hybrid). See "
                "each 'predictions' entry's 'recommended_slice' (top "
                "predicted class), 'slice_confidence' (that class's softmax "
                "probability), and 'slice_probabilities' (full distribution) "
                "- a RAG system deciding how much to trust the "
                "recommendation for a given node should look at "
                "slice_confidence, not just the top class."
            ),
            "classes_meaning": SLICE_METADATA,
        }

    print(f"\nPredicted next {horizon_seconds if horizon_seconds else window_size} "
          f"{'seconds' if horizon_seconds else 'flows'} of "
          f"{', '.join(m['key'] for m in metas)}"
          f"{' + slice recommendation' if slice_ready else ''} for {len(predictions)} nodes.")
    return result

def format_result(pred_real, node_indices, idx_to_ip, target_cols, horizon_seconds, window_size,
                  input_warnings, **extra):
    """predict()'s result for another predictor (predict_ahstgnn.py,
    predict_mgae.py): real-unit predictions (n_nodes, n_targets) clamped
    as above, one entry per node in node_indices, the same keys and target
    metadata. extra keys go at the end (split_predictions leaves them out of
    the RAG's files)."""
    for i, col in enumerate(target_cols):
        lo, hi = CLAMP_BOUNDS.get(col, (0.0, None))
        if hi is not None:
            pred_real[:, i].clamp_(lo, hi)
        else:
            pred_real[:, i].clamp_(min=lo)
    metas = [_target_meta(col) for col in target_cols]
    predictions = []
    for node_idx in node_indices:
        entry = {"ip": idx_to_ip[int(node_idx)]}
        for i, meta in enumerate(metas):
            entry[meta["key"]] = float(pred_real[node_idx, i])
        predictions.append(entry)
    return {
        "horizon_seconds": horizon_seconds,
        "window_size": window_size,
        "targets": {m["key"]: {"source_column": col, "unit": m["unit"], "description": m["description"]}
                    for col, m in zip(target_cols, metas)},
        "predictions": predictions,
        "input_warnings": input_warnings,
        **extra,
    }


def split_predictions(result, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Exactly these keys: the RAG (functions/skill.py -> prompt_builder.py)
    # dumps each per-IP file whole into the LLM prompt, so anything added
    # here - e.g. input_warnings - would change the RAG's input.
    common = {
        "horizon_seconds": result["horizon_seconds"],
        "window_size": result["window_size"],
        "targets": result["targets"]
    }

    for prediction in result["predictions"]:

        single_json = {
            **common,
            "prediction": prediction
        }

        filename = prediction["ip"].replace(".", "_") + ".json"

        with open(output_dir / filename, "w") as f:
            json.dump(single_json, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with the trained fused model.")
    parser.add_argument("--data-path", default=None, help="Override with a specific CSV path. Defaults to gnn_config.DATA_SOURCE ('csv' or 'influx').")
    parser.add_argument("--save-path", default=str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"),
                         help="Path to the trained fused checkpoint (default: gnn/output/trained_fused_model.pt).")
    parser.add_argument("--lstm-checkpoint", default=None,
                         help="LSTM weights to use instead of the path stored in the fused "
                              "checkpoint, which is absolute on the training machine - needed "
                              "when running elsewhere, e.g. in the Docker image.")
    parser.add_argument("--out", default=str(gnn_config.OUTPUT_DIR / "predictions.json"),
                         help="Path to write predictions as JSON. Defaults to "
                              "gnn/output/predictions.json; pass "
                              "--out '' to skip writing a file and only print.")
    args = parser.parse_args()

    result = predict(data_path=args.data_path, save_path=args.save_path,
                     lstm_checkpoint=args.lstm_checkpoint)
    output = json.dumps(result, indent=2)
    print(output)

    if args.out:

        gnn_config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with open(args.out, "w") as f:
            f.write(output)

        split_predictions(
            result,
            gnn_config.OUTPUT_DIR / "jsonpredictions"
        )