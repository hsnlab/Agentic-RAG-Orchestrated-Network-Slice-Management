"""
SLA Decision Logic Module

Maps model predictions (Flow Bytes/s per node) to SLA risk levels
for network slice orchestration decisions.

Risk levels:
    HIGH   → immediate action required (slice scaling, rerouting)
    MEDIUM → monitoring recommended
    LOW    → normal operation

Usage:
    from sla_decision import SLADecisionEngine
    engine = SLADecisionEngine(slice_type="URLLC")
    decision = engine.evaluate(predicted_bytes_per_sec=850000)
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal


# =========================
# SLA THRESHOLDS
# Based on sla_profiles.py packet rates × average packet sizes
# =========================
SLA_THRESHOLDS = {
    "URLLC": {
        "max_bytes_per_sec": 200 * 200,      # 500 pkt/s × 200B (max packet size)
        "min_packets_per_sec": 200,           # minimum guaranteed rate
        "max_latency_ms": 1,                  # 1ms ultra-low latency requirement
    },
    "eMBB": {
        "max_bytes_per_sec": 300 * 1500,     # 300 pkt/s × 1500B (max packet size)
        "min_packets_per_sec": 100,
        "max_latency_ms": 10,
    },
    "mMTC": {
        "max_bytes_per_sec": 100 * 150,      # 100 pkt/s × 150B (max packet size)
        "min_packets_per_sec": 50,
        "max_latency_ms": 100,
    },
}

# Risk thresholds as fraction of max_bytes_per_sec
RISK_THRESHOLDS = {
    "HIGH":   0.9,   # > 90% capacity  → critical
    "MEDIUM": 0.7,   # 70–90% capacity → warning
    "LOW":    0.0,   # < 70% capacity  → normal
}

# Orchestration actions per risk level and slice type
ORCHESTRATION_ACTIONS = {
    "URLLC": {
        "HIGH":   "IMMEDIATE: Trigger slice scaling — URLLC latency SLA at risk",
        "MEDIUM": "MONITOR: Increase sampling rate — approaching URLLC capacity",
        "LOW":    "NOMINAL: URLLC slice operating within SLA bounds",
    },
    "eMBB": {
        "HIGH":   "IMMEDIATE: Reroute eMBB traffic — throughput SLA breach imminent",
        "MEDIUM": "MONITOR: Prepare bandwidth expansion for eMBB slice",
        "LOW":    "NOMINAL: eMBB slice operating within SLA bounds",
    },
    "mMTC": {
        "HIGH":   "IMMEDIATE: Throttle mMTC devices — connection density limit reached",
        "MEDIUM": "MONITOR: mMTC device count approaching threshold",
        "LOW":    "NOMINAL: mMTC slice operating within SLA bounds",
    },
}


# =========================
# DECISION RESULT
# =========================
@dataclass
class SLADecision:
    node_ip:        str
    slice_type:     str
    predicted_bps:  float
    capacity_ratio: float
    risk_level:     Literal["HIGH", "MEDIUM", "LOW"]
    action:         str

    def __repr__(self):
        return (
            f"[{self.risk_level:6}] {self.node_ip:20} | "
            f"{self.slice_type:5} | "
            f"{self.predicted_bps:10.2f} Bytes/s | "
            f"{self.capacity_ratio*100:5.1f}% capacity | "
            f"{self.action}"
        )


# =========================
# DECISION ENGINE
# =========================
class SLADecisionEngine:
    def __init__(self, slice_type: str = "eMBB"):
        if slice_type not in SLA_THRESHOLDS:
            raise ValueError(
                f"Unknown slice type: {slice_type}. "
                f"Choose from: {list(SLA_THRESHOLDS.keys())}"
            )
        self.slice_type = slice_type
        self.thresholds = SLA_THRESHOLDS[slice_type]
        self.max_bps    = self.thresholds["max_bytes_per_sec"]

    def classify_risk(self, predicted_bps: float) -> str:
        """Classify a single prediction into a risk level."""
        ratio = predicted_bps / self.max_bps if self.max_bps > 0 else 0.0
        if ratio >= RISK_THRESHOLDS["HIGH"]:
            return "HIGH"
        elif ratio >= RISK_THRESHOLDS["MEDIUM"]:
            return "MEDIUM"
        else:
            return "LOW"

    def evaluate(self, predicted_bps: float, node_ip: str = "unknown") -> SLADecision:
        """Evaluate a single node prediction and return a decision."""
        ratio      = predicted_bps / self.max_bps if self.max_bps > 0 else 0.0
        risk_level = self.classify_risk(predicted_bps)
        action     = ORCHESTRATION_ACTIONS[self.slice_type][risk_level]

        return SLADecision(
            node_ip        = node_ip,
            slice_type     = self.slice_type,
            predicted_bps  = predicted_bps,
            capacity_ratio = ratio,
            risk_level     = risk_level,
            action         = action,
        )

    def evaluate_batch(
        self,
        predictions: np.ndarray,
        node_ips: list = None,
    ) -> pd.DataFrame:
        """
        Evaluate a batch of node predictions.

        Args:
            predictions: array of predicted Flow Bytes/s values per node
            node_ips:    optional list of IP addresses (same order as predictions)

        Returns:
            DataFrame with columns:
                node_ip, predicted_bps, capacity_ratio, risk_level, action
        """
        if node_ips is None:
            node_ips = [f"node_{i}" for i in range(len(predictions))]

        decisions = [
            self.evaluate(float(bps), ip)
            for bps, ip in zip(predictions, node_ips)
        ]

        return pd.DataFrame([{
            "node_ip":        d.node_ip,
            "slice_type":     d.slice_type,
            "predicted_bps":  round(d.predicted_bps, 2),
            "capacity_ratio": round(d.capacity_ratio, 4),
            "risk_level":     d.risk_level,
            "action":         d.action,
        } for d in decisions])

    def summary(self, decisions_df: pd.DataFrame) -> dict:
        """
        Summarize batch decisions — count per risk level.
        Useful for slice orchestration dashboards.
        """
        counts = decisions_df["risk_level"].value_counts().to_dict()
        total  = len(decisions_df)

        return {
            "slice_type":   self.slice_type,
            "total_nodes":  total,
            "HIGH":         counts.get("HIGH",   0),
            "MEDIUM":       counts.get("MEDIUM", 0),
            "LOW":          counts.get("LOW",    0),
            "HIGH_pct":     round(counts.get("HIGH",   0) / total * 100, 1),
            "MEDIUM_pct":   round(counts.get("MEDIUM", 0) / total * 100, 1),
            "LOW_pct":      round(counts.get("LOW",    0) / total * 100, 1),
        }


# =========================
# PIPELINE INTEGRATION
# Connects model output directly to SLA decisions
# =========================
def make_decisions_from_model(
    model,
    data,
    target_scaler,
    ip_to_idx: dict,
    slice_type: str = "eMBB",
) -> pd.DataFrame:
    """
    Full pipeline: GNN model → predictions → SLA decisions.

    Args:
        model:         trained GraphSAGEModel
        data:          PyG Data object (test split)
        target_scaler: fitted target StandardScaler
        ip_to_idx:     IP → node index mapping
        slice_type:    SLA profile to use

    Returns:
        DataFrame with SLA decisions per node
    """
    import torch
    from graph_builder import inverse_target_scaler

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)

    predictions = inverse_target_scaler(out, target_scaler).numpy().flatten()
    mask        = data.train_mask.numpy()
    idx_to_ip   = {v: k for k, v in ip_to_idx.items()}

    masked_preds = predictions[mask]
    masked_ips   = [idx_to_ip.get(i, f"node_{i}")
                    for i in range(len(mask)) if mask[i]]

    engine    = SLADecisionEngine(slice_type=slice_type)
    decisions = engine.evaluate_batch(masked_preds, masked_ips)

    return decisions


# =========================
# DEBUG / RUN
# =========================
if __name__ == "__main__":
    print("=== SLA Decision Engine Demo ===\n")

    for slice_type in ["URLLC", "eMBB", "mMTC"]:
        print(f"Slice: {slice_type}")
        print(f"  Max capacity: {SLA_THRESHOLDS[slice_type]['max_bytes_per_sec']:,} Bytes/s")

        engine = SLADecisionEngine(slice_type=slice_type)

        test_values = [
            SLA_THRESHOLDS[slice_type]["max_bytes_per_sec"] * 0.3,
            SLA_THRESHOLDS[slice_type]["max_bytes_per_sec"] * 0.75,
            SLA_THRESHOLDS[slice_type]["max_bytes_per_sec"] * 0.95,
        ]

        for val in test_values:
            d = engine.evaluate(val, node_ip="10.0.0.1")
            print(f"  {d}")
        print()

    # Batch example
    print("=== Batch evaluation example ===\n")
    engine = SLADecisionEngine(slice_type="eMBB")
    fake_predictions = np.random.uniform(0, 500000, size=20)
    fake_ips         = [f"10.0.0.{i}" for i in range(20)]

    df_decisions = engine.evaluate_batch(fake_predictions, fake_ips)
    print(df_decisions.to_string(index=False))

    print("\n=== Summary ===")
    summary = engine.summary(df_decisions)
    for k, v in summary.items():
        print(f"  {k}: {v}")
