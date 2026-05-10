"""
Orchestration Entry Point

Loads a trained GNN model and runs SLA risk classification
on new data from the active dataset in config.py.

Workflow:
    1. python GNN/train_gnn.py      ← train and save model
    2. python GNN/orchestration.py  ← load model and make SLA decisions

Usage:
    python GNN/orchestration.py
    python GNN/orchestration.py --slice URLLC
    python GNN/orchestration.py --slice eMBB --model trained_model.pt
    python GNN/orchestration.py --all-slices
"""

import argparse
import torch
import pandas as pd
from pathlib import Path

from config import validate
from preprocessing import preprocess
from features import time_based_split
from graph_builder import build_ip_index, df_to_graph
from train_gnn import GraphSAGEModel
from sla_decision import SLADecisionEngine, make_decisions_from_model, SLA_THRESHOLDS


VALID_SLICE_TYPES = list(SLA_THRESHOLDS.keys())


# =========================
# MODEL LOADING
# =========================
def load_model(model_path: str) -> tuple:
    """
    Load trained model and all associated scalers from checkpoint.

    Returns:
        model, node_scaler, edge_scaler, target_scaler, ip_to_idx
    """
    print(f"Loading model from: {model_path}")

    checkpoint = torch.load(model_path, weights_only=False)

    cfg = checkpoint["model_config"]
    model = GraphSAGEModel(
        in_channels     = cfg["in_channels"],
        hidden_channels = cfg["hidden_channels"],
        out_channels    = 1,
        num_layers      = cfg["num_layers"],
        dropout         = cfg["dropout"],
        use_batchnorm   = cfg["use_batchnorm"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    print(f"  Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters")

    return (
        model,
        checkpoint["node_scaler"],
        checkpoint["edge_scaler"],
        checkpoint["target_scaler"],
        checkpoint["ip_to_idx"],
    )


# =========================
# DATA LOADING FOR INFERENCE
# =========================
def load_inference_data(data_path: str, ip_to_idx: dict,
                        node_scaler, edge_scaler, target_scaler):
    """
    Load and preprocess new data, build graph using the
    trained model's IP index and scalers.

    Uses the test split for evaluation — same split as during training.
    Filters to only IPs seen during training to avoid index mismatches.
    """
    print(f"Loading data from: {data_path}")

    df = preprocess(data_path)
    _, _, test_df = time_based_split(df)

    print(f"  Test flows: {len(test_df)}")

    known_ips = set(ip_to_idx.keys())
    test_df   = test_df[
        test_df["Source IP"].isin(known_ips) &
        test_df["Destination IP"].isin(known_ips)
    ]

    if test_df.empty:
        raise ValueError(
            "No test flows remain after filtering to training IPs. "
            "The test data may contain entirely unseen IP addresses."
        )

    print(f"  Test flows (known IPs only): {len(test_df)}")

    test_data, _, _, _ = df_to_graph(
        test_df, ip_to_idx,
        node_scaler   = node_scaler,
        edge_scaler   = edge_scaler,
        target_scaler = target_scaler,
    )

    return test_data


# =========================
# PRINT SUMMARY
# =========================
def print_summary(decisions_df: pd.DataFrame, engine: SLADecisionEngine):
    summary = engine.summary(decisions_df)

    print(f"\n{'='*55}")
    print(f"SLA RISK SUMMARY — Slice: {summary['slice_type']}")
    print(f"{'='*55}")
    print(f"  Total nodes evaluated: {summary['total_nodes']}")
    print(f"  HIGH:   {summary['HIGH']:4d} nodes  ({summary['HIGH_pct']:5.1f}%)")
    print(f"  MEDIUM: {summary['MEDIUM']:4d} nodes  ({summary['MEDIUM_pct']:5.1f}%)")
    print(f"  LOW:    {summary['LOW']:4d} nodes  ({summary['LOW_pct']:5.1f}%)")
    print(f"{'='*55}")

    if summary["HIGH"] > 0:
        print("\n  HIGH RISK NODES:")
        for _, row in decisions_df[decisions_df["risk_level"] == "HIGH"].iterrows():
            print(f"    {row['node_ip']:20} | "
                  f"{row['predicted_bps']:10.2f} Bytes/s | "
                  f"{row['capacity_ratio']*100:5.1f}% capacity")
            print(f"    → {row['action']}")

    if summary["MEDIUM"] > 0:
        print("\n  MEDIUM RISK NODES:")
        for _, row in decisions_df[decisions_df["risk_level"] == "MEDIUM"].iterrows():
            print(f"    {row['node_ip']:20} | "
                  f"{row['predicted_bps']:10.2f} Bytes/s | "
                  f"{row['capacity_ratio']*100:5.1f}% capacity")
            print(f"    → {row['action']}")


# =========================
# SINGLE SLICE RUN
# =========================
def run_orchestration(slice_type: str = "eMBB",
                      model_path: str = "trained_model.pt"):
    """
    Full inference pipeline for a single slice type.
    """
    if not Path(model_path).exists():
        print(f"Model file not found: {model_path}")
        print("Run 'python GNN/train_gnn.py' first to train and save the model.")
        return

    if slice_type not in VALID_SLICE_TYPES:
        print(f"Unknown slice type: '{slice_type}'. Choose from: {VALID_SLICE_TYPES}")
        return

    model, node_scaler, edge_scaler, target_scaler, ip_to_idx = \
        load_model(model_path)

    data_path = validate()
    test_data = load_inference_data(
        data_path, ip_to_idx, node_scaler, edge_scaler, target_scaler
    )

    print(f"\nRunning SLA risk classification (slice: {slice_type})...")
    decisions_df = make_decisions_from_model(
        model, test_data, target_scaler, ip_to_idx, slice_type=slice_type
    )

    print("\n=== FULL DECISION TABLE ===")
    print(decisions_df.to_string(index=False))

    engine = SLADecisionEngine(slice_type=slice_type)
    print_summary(decisions_df, engine)

    return decisions_df


# =========================
# ALL SLICES RUN
# =========================
def run_all_slices(model_path: str = "trained_model.pt"):
    """
    Run orchestration for all slice types using a single model
    and data load — avoids redundant I/O.
    """
    if not Path(model_path).exists():
        print(f"Model file not found: {model_path}")
        print("Run 'python GNN/train_gnn.py' first.")
        return

    model, node_scaler, edge_scaler, target_scaler, ip_to_idx = \
        load_model(model_path)

    data_path = validate()
    test_data = load_inference_data(
        data_path, ip_to_idx, node_scaler, edge_scaler, target_scaler
    )

    for slice_type in VALID_SLICE_TYPES:
        print(f"\n{'#'*55}")
        print(f"# Slice: {slice_type}")
        print(f"{'#'*55}")

        decisions_df = make_decisions_from_model(
            model, test_data, target_scaler, ip_to_idx, slice_type=slice_type
        )

        print(decisions_df.to_string(index=False))

        engine = SLADecisionEngine(slice_type=slice_type)
        print_summary(decisions_df, engine)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    DEFAULT_MODEL_PATH = str(Path(__file__).parent / "trained_model.pt")

    parser = argparse.ArgumentParser(
        description="GNN-based SLA risk orchestration"
    )
    parser.add_argument(
        "--slice",
        default="eMBB",
        choices=VALID_SLICE_TYPES,
        help="SLA slice type to evaluate (default: eMBB)"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help="Path to trained model checkpoint (default: trained_model.pt)"
    )
    parser.add_argument(
        "--all-slices",
        action="store_true",
        help="Run evaluation for all slice types (URLLC, eMBB, mMTC)"
    )
    args = parser.parse_args()

    if args.all_slices:
        run_all_slices(model_path=args.model)
    else:
        run_orchestration(slice_type=args.slice, model_path=args.model)
