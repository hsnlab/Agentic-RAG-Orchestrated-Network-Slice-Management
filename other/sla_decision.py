"""
SLA Decision Logic Module

Maps model predictions (Flow Bytes/s per node) to SLA risk levels
for network slice orchestration decisions.

Two improvements over the static threshold approach:

    1. Percentile-based dynamic thresholds
       Instead of fixed capacity values, HIGH/MEDIUM/LOW boundaries are
       computed from the actual prediction distribution. This ensures the
       classification is always informative regardless of absolute scale.

    2. Multi-criterion classification
       Each slice type uses a different primary criterion:
           URLLC  -> latency-first  (Flow IAT Mean drives risk)
           eMBB   -> throughput-first (Flow Bytes/s drives risk)
           mMTC   -> packet-rate-first (Flow Packets/s drives risk)
       A secondary criterion can escalate risk even if the primary is low.

Risk levels:
    HIGH   -> immediate action required (slice scaling, rerouting)
    MEDIUM -> monitoring recommended
    LOW    -> normal operation
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Literal, Optional


# =========================
# STATIC SLA PROFILES
# Used for reference / documentation — not for direct thresholding
# =========================
SLA_THRESHOLDS = {
    "URLLC": {
        "max_bytes_per_sec":    200 * 200,
        "min_packets_per_sec":  200,
        "max_latency_ms":       1,
    },
    "eMBB": {
        "max_bytes_per_sec":    300 * 1500,
        "min_packets_per_sec":  100,
        "max_latency_ms":       10,
    },
    "mMTC": {
        "max_bytes_per_sec":    100 * 150,
        "min_packets_per_sec":  50,
        "max_latency_ms":       100,
    },
}

# Percentile boundaries for dynamic thresholding
# HIGH:   top X% of predictions -> critical
# MEDIUM: next Y% -> warning
# LOW:    rest   -> normal
PERCENTILE_THRESHOLDS = {
    "URLLC": {"high_pct": 85, "medium_pct": 60},
    "eMBB":  {"high_pct": 90, "medium_pct": 70},
    "mMTC":  {"high_pct": 75, "medium_pct": 50},
}

# Primary criterion per slice type
# Determines which metric drives the risk classification
SLICE_PRIMARY_CRITERION = {
    "URLLC": "latency",    # IAT Mean -> latency proxy
    "eMBB":  "throughput", # Flow Bytes/s
    "mMTC":  "packet_rate",# Flow Packets/s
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
    node_ip:          str
    slice_type:       str
    predicted_bps:    float
    capacity_ratio:   float   # predicted_bps / dynamic high threshold
    risk_level:       Literal["HIGH", "MEDIUM", "LOW"]
    action:           str
    primary_criterion: str    # which metric drove the decision
    escalated:        bool    # True if secondary criterion raised the level

    def __repr__(self):
        esc = " [escalated]" if self.escalated else ""
        return (
            f"[{self.risk_level:6}] {self.node_ip:20} | "
            f"{self.slice_type:5} | "
            f"{self.predicted_bps:10.2f} Bytes/s | "
            f"{self.capacity_ratio*100:5.1f}% | "
            f"{self.primary_criterion}{esc} | "
            f"{self.action}"
        )


# =========================
# DYNAMIC THRESHOLD CALCULATOR
# =========================
class DynamicThresholds:
    """
    Computes HIGH/MEDIUM boundaries from the actual prediction distribution.

    Args:
        predictions_bps: array of predicted Flow Bytes/s for all nodes
        slice_type:      SLA slice type
    """

    def __init__(self, predictions_bps: np.ndarray, slice_type: str):
        pcts          = PERCENTILE_THRESHOLDS[slice_type]
        self.high_bps   = np.percentile(predictions_bps, pcts["high_pct"])
        self.medium_bps = np.percentile(predictions_bps, pcts["medium_pct"])
        self.slice_type = slice_type

        print(f"  [{slice_type}] Dynamic thresholds — "
              f"MEDIUM: {self.medium_bps:,.0f} B/s "
              f"(p{pcts['medium_pct']}), "
              f"HIGH: {self.high_bps:,.0f} B/s "
              f"(p{pcts['high_pct']})")

    def classify_bps(self, bps: float) -> tuple[str, float]:
        """Returns (risk_level, capacity_ratio) based on throughput."""
        ratio = bps / self.high_bps if self.high_bps > 0 else 0.0
        if bps >= self.high_bps:
            return "HIGH", ratio
        elif bps >= self.medium_bps:
            return "MEDIUM", ratio
        else:
            return "LOW", ratio


# =========================
# MULTI-CRITERION CLASSIFIER
# =========================
def classify_multi_criterion(
    slice_type:    str,
    predicted_bps: float,
    thresholds:    DynamicThresholds,
    iat_mean:      Optional[float] = None,
    packets_per_s: Optional[float] = None,
) -> tuple[str, str, bool]:
    """
    Classify a node using both primary and secondary criteria.

    Primary criterion per slice:
        URLLC  -> latency (IAT Mean): escalates if IAT exceeds SLA limit
        eMBB   -> throughput (Bytes/s): main signal
        mMTC   -> packet rate: escalates if packets/s drops below minimum

    Secondary criterion can escalate risk but never lower it.

    Returns:
        (risk_level, primary_criterion_label, escalated)
    """
    sla          = SLA_THRESHOLDS[slice_type]
    primary      = SLICE_PRIMARY_CRITERION[slice_type]
    base_level, ratio = thresholds.classify_bps(predicted_bps)
    escalated    = False

    if slice_type == "URLLC":
        # Primary: latency (IAT Mean as proxy, converted ms -> ms)
        # Escalate if IAT Mean exceeds the 1ms latency budget
        if iat_mean is not None:
            iat_ms = iat_mean / 1000.0  # IAT Mean is in microseconds in CICFlowMeter
            if iat_ms > sla["max_latency_ms"]:
                if base_level == "LOW":
                    base_level = "MEDIUM"
                    escalated  = True
                elif base_level == "MEDIUM":
                    base_level = "HIGH"
                    escalated  = True

    elif slice_type == "eMBB":
        # Primary: throughput — no secondary escalation needed,
        # throughput is the defining SLA metric for eMBB
        pass

    elif slice_type == "mMTC":
        # Primary: packet rate
        # Escalate if packets/s drops below minimum guaranteed rate
        # (low rate = many devices starving)
        if packets_per_s is not None:
            if packets_per_s < sla["min_packets_per_sec"]:
                if base_level == "LOW":
                    base_level = "MEDIUM"
                    escalated  = True
                elif base_level == "MEDIUM":
                    base_level = "HIGH"
                    escalated  = True

    return base_level, primary, escalated


# =========================
# DECISION ENGINE
# =========================
class SLADecisionEngine:
    """
    Classifies nodes into SLA risk levels using:
        - percentile-based dynamic thresholds
        - multi-criterion escalation logic

    Args:
        slice_type:      one of "URLLC", "eMBB", "mMTC"
        predictions_bps: full array of predictions — used to fit thresholds
    """

    def __init__(self, slice_type: str, predictions_bps: np.ndarray):
        if slice_type not in SLA_THRESHOLDS:
            raise ValueError(
                f"Unknown slice type: '{slice_type}'. "
                f"Choose from: {list(SLA_THRESHOLDS.keys())}"
            )
        self.slice_type = slice_type
        self.thresholds = DynamicThresholds(predictions_bps, slice_type)

    def evaluate(self, predicted_bps: float, node_ip: str = "unknown",
                 iat_mean: Optional[float] = None,
                 packets_per_s: Optional[float] = None) -> SLADecision:
        """Evaluate a single node."""
        risk_level, primary, escalated = classify_multi_criterion(
            self.slice_type, predicted_bps, self.thresholds,
            iat_mean=iat_mean, packets_per_s=packets_per_s,
        )
        _, ratio = self.thresholds.classify_bps(predicted_bps)
        action   = ORCHESTRATION_ACTIONS[self.slice_type][risk_level]

        return SLADecision(
            node_ip           = node_ip,
            slice_type        = self.slice_type,
            predicted_bps     = predicted_bps,
            capacity_ratio    = ratio,
            risk_level        = risk_level,
            action            = action,
            primary_criterion = primary,
            escalated         = escalated,
        )

    def evaluate_batch(self, predictions: np.ndarray,
                       node_ips: list = None,
                       iat_means: Optional[np.ndarray] = None,
                       packets_per_s: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Evaluate all nodes and return a sorted DataFrame."""
        if node_ips is None:
            node_ips = [f"node_{i}" for i in range(len(predictions))]

        rows = []
        for i, (bps, ip) in enumerate(zip(predictions, node_ips)):
            iat = float(iat_means[i])    if iat_means    is not None else None
            pps = float(packets_per_s[i]) if packets_per_s is not None else None
            d   = self.evaluate(float(bps), ip, iat_mean=iat, packets_per_s=pps)
            rows.append({
                "node_ip":          d.node_ip,
                "slice_type":       d.slice_type,
                "predicted_bps":    round(d.predicted_bps,  2),
                "capacity_ratio":   round(d.capacity_ratio, 4),
                "risk_level":       d.risk_level,
                "primary_criterion":d.primary_criterion,
                "escalated":        d.escalated,
                "action":           d.action,
            })

        df        = pd.DataFrame(rows)
        order_map = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
        df["_ord"] = df["risk_level"].map(order_map)
        df = (df.sort_values(["_ord", "predicted_bps"], ascending=[True, False])
                .drop(columns="_ord")
                .reset_index(drop=True))
        return df

    def summary(self, decisions_df: pd.DataFrame) -> dict:
        counts = decisions_df["risk_level"].value_counts().to_dict()
        total  = len(decisions_df)
        result = {"slice_type": self.slice_type, "total_nodes": total}
        for level in ["HIGH", "MEDIUM", "LOW"]:
            n = counts.get(level, 0)
            result[level]          = n
            result[f"{level}_pct"] = round(n / total * 100, 1) if total > 0 else 0.0
        escalated = decisions_df["escalated"].sum() if "escalated" in decisions_df else 0
        result["escalated"] = int(escalated)
        return result


# =========================
# PIPELINE INTEGRATION
# =========================
def make_decisions_from_model(
    model,
    data,
    target_scaler,
    ip_to_idx: dict,
    slice_type: str = "eMBB",
) -> pd.DataFrame:
    """
    Full pipeline: GNN predictions -> dynamic thresholds -> multi-criterion decisions.

    Passes node-level IAT Mean and Packets/s to the engine when available
    in the graph's node feature matrix (used for secondary criterion escalation).

    Args:
        model:         trained GraphSAGEModel (eval mode)
        data:          PyG Data object (test graph)
        target_scaler: fitted StandardScaler for Flow Bytes/s
        ip_to_idx:     {ip_str: node_index} from training
        slice_type:    SLA profile to use

    Returns:
        DataFrame with SLA decisions per active source node
    """
    import torch
    from graph_builder import inverse_target_scaler

    model.eval()
    with torch.no_grad():
        out = model(data.x, data.edge_index)

    pred_orig = inverse_target_scaler(out, target_scaler)
    pred_bps  = pred_orig.squeeze(1).numpy()

    mask        = data.train_mask.numpy()
    active_idxs = np.where(mask)[0]
    active_bps  = pred_bps[active_idxs]

    idx_to_ip   = {v: k for k, v in ip_to_idx.items()}
    active_ips  = [idx_to_ip.get(i, f"node_{i}") for i in active_idxs]

    # Extract secondary criterion features from node feature matrix if available
    # Node features order (from graph_builder.py):
    #   src: [Flow Duration, Flow Bytes/s, Flow Packets/s, Flow IAT Mean,
    #         Flow IAT Std, Bwd IAT Mean, Bwd IAT Std,
    #         Active Mean, Active Std, Idle Mean, Idle Std]  -> indices 0-10
    #   dst: [Flow Duration, Flow Bytes/s, Flow Packets/s,
    #         Flow IAT Std, Active Mean, Idle Mean]          -> indices 11-16
    x_active = data.x[active_idxs].numpy()

    # src_Flow Packets/s = index 2, src_Flow IAT Mean = index 3
    iat_means    = x_active[:, 3] if x_active.shape[1] > 3  else None
    packets_per_s = x_active[:, 2] if x_active.shape[1] > 2 else None

    engine = SLADecisionEngine(
        slice_type      = slice_type,
        predictions_bps = active_bps,   # thresholds fit on this batch
    )
    decisions = engine.evaluate_batch(
        predictions   = active_bps,
        node_ips      = active_ips,
        iat_means     = iat_means,
        packets_per_s = packets_per_s,
    )
    return decisions


# =========================
# DEBUG / RUN
# =========================
if __name__ == "__main__":
    print("=== SLA Decision Engine Demo (dynamic thresholds + multi-criterion) ===\n")

    rng = np.random.default_rng(42)

    for slice_type in ["URLLC", "eMBB", "mMTC"]:
        print(f"Slice: {slice_type}")
        fake_bps = rng.uniform(0, SLA_THRESHOLDS[slice_type]["max_bytes_per_sec"] * 1.2, 50)
        engine   = SLADecisionEngine(slice_type=slice_type, predictions_bps=fake_bps)

        fake_ips = [f"10.0.0.{i}" for i in range(50)]
        fake_iat = rng.uniform(500, 2000, 50)   # microseconds
        fake_pps = rng.uniform(20,  300,  50)

        df = engine.evaluate_batch(fake_bps, fake_ips,
                                   iat_means=fake_iat,
                                   packets_per_s=fake_pps)
        print(df[["node_ip", "predicted_bps", "capacity_ratio",
                  "risk_level", "escalated", "action"]].to_string(index=False))
        print()
        summary = engine.summary(df)
        print(f"  HIGH: {summary['HIGH']} | MEDIUM: {summary['MEDIUM']} | "
              f"LOW: {summary['LOW']} | Escalated: {summary['escalated']}\n")