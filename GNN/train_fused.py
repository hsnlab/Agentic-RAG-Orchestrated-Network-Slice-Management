"""
train_fused.py
===============
End-to-end training/inference for the LSTM+GNN fused model.

Training
--------
1. Load ONE canonical preprocessed dataframe (fusion.load_canonical_df) -
   this is what fixes the filter_outliers mismatch between the LSTM and
   GNN pipelines; both derive from this single object.
2. Load the LSTM checkpoint (network_traffic_model.run_pipeline(...,
   save_path=...), trained directly on IoT data).
3. Build GNN windows via graph_builder.build_windowed_graphs_from_df,
   passing the LSTM model + series so each window's Data object gets a
   data.context vector attached (the as-of join from fusion.py).
4. Train FusedGraphSAGEModel in two stages (train_gnn.train_two_stage):
   the GNN + fusion layer on the regression loss only, then the slice head
   alone on the frozen model - training both jointly cost ~20% regression
   accuracy (the fusion ablation, ablation_fusion.py in git history);
   --joint restores it. The LSTM is frozen
   throughout (see note below).

Inference
---------
Same shape: build the window's graph + as-of LSTM context the same way,
call model(x, edge_index, context, batch=None), inverse-transform.

Why the LSTM stays frozen here
-------------------------------
The LSTM is trained separately, directly on IoT traffic
(network_traffic_model.run_pipeline), with its own FCM/WES calibration
persisted alongside the weights. Training GNN loss gradients back into it
here would optimize it for "produce context useful to the GNN" rather
than "accurately model IoT dynamics" - overwriting that calibration.
Start frozen; only consider unfreezing at a very low LR once the fused
model is stable, and treat it as a separate decision.
"""

import numpy as np
import torch
from pathlib import Path

import gnn_config
from network_traffic_model import load_model as load_lstm, load_pn_stats, _build_pn_norm
from fusion import load_canonical_df
from graph_builder import build_windowed_graphs_from_df, node_feature_ranges, TARGET_COLS
from slice_labeling import SLICE_CLASSES, SLICE_TO_IDX
from train_gnn import (
    FusedGraphSAGEModel, train_model, train_two_stage, evaluate_detailed, print_results,
    get_device,
)


def build_lstm_series(df, lstm_checkpoint: str, n_clusters: int = 5, wes_alpha: float = 0.5):
    """
    The LSTM does NOT train on raw "Flow Bytes/s" - it trains on Pn_norm,
    the output of FCM clustering -> weighted exponential smoothing ->
    min-max normalize to [0,2] (network_traffic_model._build_pn_norm).

    This applies the checkpoint's OWN persisted calibration (the exact
    cluster centres and normalisation bounds run_pipeline()'s save_path
    fit and saved) rather than refitting fresh - refitting (even on the
    same data) gives FCM a new random init each time, decorrelating the
    LSTM's context output from what its frozen weights were actually
    calibrated against.

    df["Flow Bytes/s"] is already log1p'd by preprocess(), so already_log=True.
    """
    raw = df["Flow Bytes/s"].values.astype(np.float32)
    stats = load_pn_stats(lstm_checkpoint)

    if stats is not None:
        print(f"Applying persisted Pn-pipeline calibration from '{lstm_checkpoint}' "
              f"(n_clusters={stats['n_clusters']}, wes_alpha={stats['wes_alpha']}) - "
              f"no refit.")
        pn_stats = _build_pn_norm(
            raw, n_clusters=stats["n_clusters"], wes_alpha=stats["wes_alpha"],
            already_log=True, label="Fusion",
            centres=stats["centres"], pn_min=stats["pn_min"], pn_max=stats["pn_max"],
        )
    else:
        print(f"WARNING: '{lstm_checkpoint}' has no persisted Pn-pipeline calibration ")
        pn_stats = _build_pn_norm(
            raw, n_clusters=n_clusters, wes_alpha=wes_alpha,
            already_log=True, label="Fusion",
        )
    return pn_stats["Pn_norm"]


def run_fused_training(
    data_path: str = None,
    lstm_checkpoint: str = str(gnn_config.OUTPUT_DIR / "lstm_weights.pt"),
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    lstm_lookback: int = 48,
    lstm_n_clusters: int = 5,   # MUST match what run_pipeline()'s save_path checkpoint used
    lstm_wes_alpha: float = 0.5,  # MUST match what run_pipeline()'s save_path checkpoint used
    window_size: int = 750,
    horizon_seconds: float = 600.0,
    stride: int =250,
    hidden_channels: int = 128,
    num_layers: int = 3,
    dropout: float = 0.3,
    fusion_mode: str = "film",
    lr: float = 0.0015,
    weight_decay: float = 0.0001,
    batch_size: int = 16,
    grad_clip: float = 0.5,
    patience: int = 150,
    consistency_weight: float = 0.1,  # 0 = off. See train_gnn.compute_consistency_loss
                                      # and ablation_consistency.py for why 0.1.
    two_stage: bool = True,  # False = slice head trained jointly (the old behaviour)
    save_path: str = str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"),
    pkt_len_max: float | None = None,  # the capture's largest packet; None = 1460 B
):
    device = get_device()

    # 1. ONE canonical dataframe for both models. data_path=None (default)
    #    -> load_canonical_df reads gnn_config.DATA_SOURCE ("csv" or
    #    "influx") itself. Pass an explicit path here only to override
    #    that for a one-off run against a specific CSV.
    df = load_canonical_df(data_path, filter_outliers=True, label_slices=True)

    # 2. LSTM, frozen. Its input series is Pn_norm (FCM+WES+normalize),
    #    NOT raw Flow Bytes/s - see build_lstm_series() docstring.
    lstm_model = load_lstm(lstm_checkpoint, num_hidden=lstm_hidden, dropout=lstm_dropout)
    lstm_model.eval()
    for p in lstm_model.parameters():
        p.requires_grad = False
    lstm_model.to(device)

    series = build_lstm_series(df, lstm_checkpoint, n_clusters=lstm_n_clusters, wes_alpha=lstm_wes_alpha)

    # 3. GNN windows with as-of LSTM context attached.
    train_graphs, val_graphs, test_graphs, ip_to_idx, node_scaler, edge_scaler, target_scaler = \
        build_windowed_graphs_from_df(
            df, window_size=window_size,
            lstm_model=lstm_model, lstm_series=series, lstm_lookback=lstm_lookback,
            lstm_device=device, horizon_seconds=horizon_seconds, stride=stride,
        )

    # The consistency constraints bound packet lengths by the flow meter's
    # largest packet (train_gnn.consistency_gaps reads it off the target
    # scaler, as benchmark.run sets it). 1460 B unless the capture has larger
    # ones, e.g. 5G-CGAD's coalesced NAT segments.
    if pkt_len_max:
        target_scaler.pkt_len_max = float(pkt_len_max)
        print(f"Consistency constraints: packets up to {pkt_len_max:g} B")

    ctx_dim = train_graphs[0].context.shape[1]
    out_channels = train_graphs[0].y.shape[1]  # len(TARGET_COLS)
    print(f"\nGraph stats (per window):")
    print(f"  Nodes:    {train_graphs[0].num_nodes}")
    print(f"  Edges:    {train_graphs[0].num_edges}")
    print(f"  Features: {train_graphs[0].num_node_features}")
    print(f"  LSTM context dim: {ctx_dim}")
    print(f"  Train windows: {len(train_graphs)}")
    print(f"  Val windows:   {len(val_graphs)}")
    print(f"  Test windows:  {len(test_graphs)}")
    print(f"  Prediction targets ({out_channels}): {TARGET_COLS}")

    model = FusedGraphSAGEModel(
        in_channels       = train_graphs[0].num_node_features,
        hidden_channels    = hidden_channels,
        out_channels       = out_channels,
        lstm_context_dim   = ctx_dim,
        num_layers         = num_layers,
        dropout             = dropout,
        use_batchnorm       = True,
        fusion_mode         = fusion_mode,
        num_slice_classes   = len(SLICE_CLASSES),
    )
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("\nTraining fused model...")

    # Whether ANY training window had at least one slice-labeled node - if
    # not (e.g. this run's data had no device/app "Label" column, such as
    # live-only Influx traffic), the classification term in
    # compute_fused_loss was skipped on every batch and slice_head never
    # received a gradient - its weights are still just random init.
    # Persisted below so predict_fused.py can tell a genuinely-trained
    # slice head from a structurally-present-but-untrained one, instead of
    # silently handing the RAG a meaningless "recommended_slice".
    slice_trained = any(bool(g.slice_mask.any()) for g in train_graphs)
    if not slice_trained:
        print("WARNING: no slice-labeled nodes found in any training window - "
              "the slice classification head will train to nothing meaningful. "
              "Check that load_canonical_df(..., label_slices=True) actually "
              "found a 'Label' column (see slice_labeling.py's printed output "
              "above) if this is unexpected.")

    train = train_two_stage if two_stage else train_model
    model = train(
        model, train_graphs, val_graphs, target_scaler,
        epochs=10000, lr=lr, weight_decay=weight_decay,
        patience=patience, grad_clip=grad_clip, batch_size=batch_size,
        device=device, fused=True, consistency_weight=consistency_weight,
    )

    print("\nEvaluating on test set...")
    results = evaluate_detailed(model, test_graphs, target_scaler, device=device, fused=True)
    print_results("FUSED MODEL - FINAL TEST RESULTS", results)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state":  model.state_dict(),
        "model_config": {
            "in_channels":     train_graphs[0].num_node_features,
            "hidden_channels": hidden_channels,
            "num_layers":      num_layers,
            "dropout":         dropout,
            "use_batchnorm":   True,
            "lstm_context_dim": ctx_dim,
            "fusion_mode":     fusion_mode,
            "out_channels":    out_channels,
            "num_slice_classes": len(SLICE_CLASSES),
        },
        "node_scaler":   node_scaler,
        "edge_scaler":   edge_scaler,
        "target_scaler": target_scaler,
        "ip_to_idx":     ip_to_idx,
        "window_size":   window_size,
        "horizon_seconds": horizon_seconds,
        "lstm_checkpoint": lstm_checkpoint,
        "lstm_lookback":   lstm_lookback,
        "target_cols":     TARGET_COLS,
        "slice_classes":   SLICE_CLASSES,
        "slice_to_idx":    SLICE_TO_IDX,
        "slice_trained":   slice_trained,
        "consistency_weight": consistency_weight,
        "two_stage":       two_stage,
        # What predict_fused.py checks live windows against.
        "input_ranges":    node_feature_ranges(train_graphs, node_scaler),
    }, save_path)
    print(f"\nSaved fused model to: {save_path}")
    return model, results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the fused LSTM+GNN model.")
    parser.add_argument("--data-path", default=None,
                         help="Override CSV path. Defaults to gnn_config.DATA_SOURCE ('csv' or 'influx').")
    parser.add_argument("--lstm-checkpoint", default=str(gnn_config.OUTPUT_DIR / "lstm_weights.pt"),
                         help="Path to the LSTM checkpoint from network_traffic_model.py's "
                              "run_pipeline(save_path=...) (default: gnn/output/lstm_weights.pt).")
    parser.add_argument("--lstm-hidden", type=int, default=128)
    parser.add_argument("--lstm-dropout", type=float, default=0.2)
    parser.add_argument("--lstm-lookback", type=int, default=48)
    parser.add_argument("--lstm-n-clusters", type=int, default=5,
                         help="MUST match what the lstm_checkpoint's run_pipeline() call used.")
    parser.add_argument("--lstm-wes-alpha", type=float, default=0.5,
                         help="MUST match what the lstm_checkpoint's run_pipeline() call used.")
    parser.add_argument("--window-size", type=int, default=1500)
    parser.add_argument("--horizon-seconds", type=float, default=600.0,
                         help="MUST match train_gnn.py's HORIZON_SECONDS constant for a fair "
                              "fused-vs-non-fused comparison.")
    parser.add_argument("--stride", type=int, default=250,
                         help="None (default) = non-overlapping windows (original behavior). "
                              "A value < window_size gives overlapping windows - e.g. --stride 250 "
                              "with the default --window-size 750 roughly triples usable windows "
                              "from the same data. MUST match train_gnn.py's STRIDE constant for a "
                              "fair fused-vs-non-fused comparison. See graph_builder."
                              "build_windowed_graphs_from_df's 'Overlapping windows (stride)' "
                              "docstring section for how the train/val/test split stays leakage-free.")
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--fusion-mode", default="film", choices=["film", "concat"])
    parser.add_argument("--lr", type=float, default=0.0015)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--consistency-weight", type=float, default=0.1,
                         help="Weight of the moment-consistency penalty (train_gnn."
                              "compute_consistency_loss) added to the training loss. "
                              "Default 0.1: in the 3-seed ablation (ablation_consistency.py) "
                              "it kept served MAE unchanged and cut predictions clipped to 0 "
                              "from 12.7%% to 3.8%%. 0 = off, i.e. the original objective.")
    parser.add_argument("--joint", action="store_true",
                         help="Train the slice head jointly with the regression, as before "
                              "two-stage training. Costs ~20%% regression accuracy "
                              "(the fusion ablation); kept for comparison.")
    parser.add_argument("--save-path", default=str(gnn_config.OUTPUT_DIR / "trained_fused_model.pt"),
                         help="Where to write the trained fused checkpoint "
                              "(default: gnn/output/trained_fused_model.pt).")
    parser.add_argument("--pkt-len-max", type=float, default=None,
                        help="Largest packet (bytes) the consistency constraints allow; default "
                             "1460. Captures with larger packets need theirs - `python datasets.py` "
                             "prints it per dataset (5G-CGAD's coalesced NAT segments).")
    args = parser.parse_args()

    run_fused_training(
        data_path        = args.data_path,
        lstm_checkpoint  = args.lstm_checkpoint,
        lstm_hidden      = args.lstm_hidden,
        lstm_dropout     = args.lstm_dropout,
        lstm_lookback    = args.lstm_lookback,
        lstm_n_clusters  = args.lstm_n_clusters,
        lstm_wes_alpha   = args.lstm_wes_alpha,
        window_size      = args.window_size,
        horizon_seconds  = args.horizon_seconds,
        stride           = args.stride,
        hidden_channels  = args.hidden_channels,
        num_layers       = args.num_layers,
        dropout          = args.dropout,
        fusion_mode      = args.fusion_mode,
        lr               = args.lr,
        weight_decay     = args.weight_decay,
        batch_size       = args.batch_size,
        grad_clip        = args.grad_clip,
        patience         = args.patience,
        consistency_weight = args.consistency_weight,
        two_stage        = not args.joint,
        save_path        = args.save_path,
        pkt_len_max      = args.pkt_len_max,
    )