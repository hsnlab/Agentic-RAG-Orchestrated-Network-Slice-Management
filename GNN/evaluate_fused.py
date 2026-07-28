"""
evaluate_fused.py
==================
Re-run R2/MAE/RMSE evaluation for an already-trained fused checkpoint,
without retraining. This is the same evaluate_detailed() + print_results()
report train_fused.py prints once at the end of training - just reloaded
on demand against a frozen model.

Two ways to use it
-------------------
1. Re-check the ORIGINAL held-out test set (default): rebuilds the exact
   same windows + 80/10/10 split train_fused.py used, against whatever
   gnn_config is currently pointed at. If that's still the same dataset
   the checkpoint was trained on, the windowing is deterministic, so this
   reproduces the original test-set numbers exactly - useful when you
   just want to see them again without re-running training.

2. Evaluate against FRESH data (--full): point gnn_config at a different
   CSV/measurement (e.g. new synthetic data collected after training) and
   pass --full. There's no "held out" split to speak of when the data is
   entirely new - every window is out-of-sample by construction - so this
   evaluates every window built from the current data instead of only the
   trailing 10%.

Either way, the checkpoint's PERSISTED node/edge/target scalers are
applied, never refit - see graph_builder.build_windowed_graphs_from_df's
existing_scalers param. Refitting scalers on new data would silently put
the evaluation on a different scale than the model was trained on, making
any R2/MAE number meaningless even though nothing would error.

Nothing here calls train_model() or touches gradients - the model stays
in eval() mode throughout (evaluate_detailed already does this).
"""

from __future__ import annotations

import argparse
import json

import torch

from fusion import load_canonical_df
from graph_builder import build_windowed_graphs_from_df
from train_gnn import evaluate_detailed, print_results, get_device
from train_fused import build_lstm_series
from network_traffic_model import load_model as load_lstm
from predict_fused import load_fused_checkpoint


def evaluate(
    data_path: str = None,
    save_path: str = "trained_fused_model.pt",
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    full: bool = False,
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

    # Full historical pull, NOT predict_fused.py's "just enough for one
    # live window" fetch - evaluation needs many windows to produce a
    # meaningful aggregate R2/MAE, not one point prediction. data_path=None
    # defers to gnn_config.DATA_SOURCE ("csv" or "influx") same as training.
    df = load_canonical_df(data_path, filter_outliers=True)

    # Frozen LSTM, exact persisted Pn-pipeline calibration - no refit.
    # Same as train_fused.py/predict_fused.py.
    lstm_model = load_lstm(lstm_checkpoint, num_hidden=lstm_hidden, dropout=lstm_dropout)
    lstm_model.eval()
    for p in lstm_model.parameters():
        p.requires_grad = False
    lstm_model.to(device)

    series = build_lstm_series(df, lstm_checkpoint)

    train_graphs, val_graphs, test_graphs, ip_to_idx, ns, es, ts = build_windowed_graphs_from_df(
        df, window_size=window_size,
        lstm_model=lstm_model, lstm_series=series, lstm_lookback=lstm_lookback,
        lstm_device=device, horizon_seconds=horizon_seconds,
        existing_scalers=(node_scaler, edge_scaler, target_scaler),
    )

    if full:
        graphs = train_graphs + val_graphs + test_graphs
        tag = "FUSED MODEL - RE-EVALUATION (full dataset, no retraining)"
    else:
        graphs = test_graphs
        tag = "FUSED MODEL - RE-EVALUATION (original test split, no retraining)"

    results = evaluate_detailed(model, graphs, target_scaler, device=device, fused=True)
    print_results(tag, results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Re-evaluate a trained fused checkpoint's R2/MAE without retraining."
    )
    parser.add_argument("--data-path", default=None,
                         help="Override with a specific CSV path. Defaults to "
                              "gnn_config.DATA_SOURCE ('csv' or 'influx').")
    parser.add_argument("--save-path", default="trained_fused_model.pt",
                         help="Path to the trained fused checkpoint.")
    parser.add_argument("--full", action="store_true",
                         help="Evaluate on every window built from the current "
                              "data instead of just the original test split - "
                              "use this when pointing at fresh data the model "
                              "has never seen at all, where there's no "
                              "meaningful 'held out' subset.")
    parser.add_argument("--out", default="evaluation.json",
                         help="Path to write the results dict as JSON. Pass "
                              "--out '' to skip writing a file.")
    args = parser.parse_args()

    results = evaluate(
        data_path=args.data_path, save_path=args.save_path, full=args.full,
    )
