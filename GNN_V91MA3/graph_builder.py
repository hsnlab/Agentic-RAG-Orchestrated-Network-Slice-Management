import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
from typing import Tuple

from preprocessing import preprocess
from features import time_based_split


# =========================
# NODE FEATURE COLUMNS
# src and dst features are kept separate to distinguish sender vs receiver roles.
# "Flow IAT Mean" is intentionally excluded — it is used as the target.
# =========================
NODE_FEATURE_COLS_SRC = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
]

NODE_FEATURE_COLS_DST = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Std",
    "Active Mean",
    "Idle Mean",
]

# edge features — these describe the flow between two nodes directly.
# "Flow IAT Mean" excluded here too, as it is the target.
EDGE_FEATURE_COLS = [
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow Duration",
    "Flow IAT Std",
    "Active Mean",
    "Idle Mean",
]


# =========================
# IP → NODE INDEX MAPPING
# =========================
def build_ip_index(df: pd.DataFrame) -> dict:
    """
    Each unique IP is assigned a unique integer index.
    The nodes of the graph will be these IPs.

    Returns:
        ip_to_idx: {"1.2.3.4": 0, "5.6.7.8": 1, ...}
    """
    all_ips = pd.concat([df["Source IP"], df["Destination IP"]]).unique()
    ip_to_idx = {ip: idx for idx, ip in enumerate(all_ips)}
    return ip_to_idx


# =========================
# NODE FEATURES
# (iterrows) + (src/dst separation)
# =========================
def build_node_features(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    Node feature matrix: aggregated statistics per IP.

    Source and destination roles are kept separate:
    - Source features: full set (sender behavior)
    - Destination features: subset (receiver behavior)
    Final feature vector = [src_features | dst_features] concatenated.

    Uses vectorized groupby instead of iterrows for performance.
    Shape: [num_nodes, len(NODE_FEATURE_COLS_SRC) + len(NODE_FEATURE_COLS_DST)]
    """
    n_nodes = len(ip_to_idx)
    n_src   = len(NODE_FEATURE_COLS_SRC)
    n_dst   = len(NODE_FEATURE_COLS_DST)

    node_features = np.zeros((n_nodes, n_src + n_dst))

    # Source side aggregation — vectorized
    src_agg = df.groupby("Source IP")[NODE_FEATURE_COLS_SRC].mean()
    for ip, row in src_agg.iterrows():
        if ip in ip_to_idx:
            node_features[ip_to_idx[ip], :n_src] = row.values

    # Destination side aggregation — vectorized
    dst_agg = df.groupby("Destination IP")[NODE_FEATURE_COLS_DST].mean()
    for ip, row in dst_agg.iterrows():
        if ip in ip_to_idx:
            node_features[ip_to_idx[ip], n_src:] = row.values

    return torch.tensor(node_features, dtype=torch.float)


# =========================
# EDGE INDEX + EDGE FEATURES
# edges aggregated per (src, dst) pair — reduces noise and duplication.
# edge features are scaled separately.
# =========================
def build_edges(df: pd.DataFrame, ip_to_idx: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Edge list and edge feature matrix.

    One edge per unique (Source IP, Destination IP) pair,
    with features averaged across all flows between that pair.
    This reduces edge duplication and noise compared to one edge per flow.

    Self-loops are added for every node so that GCN/GraphSAGE can
    aggregate a node's own features during message passing.
    Self-loop edge features are set to zeros.

    edge_index shape: [2, num_edges + num_nodes]
    edge_attr shape:  [num_edges + num_nodes, num_edge_features]
    """
    # Aggregate flows between the same src-dst pair
    edge_agg = (
        df.groupby(["Source IP", "Destination IP"])[EDGE_FEATURE_COLS]
        .mean()
        .reset_index()
    )

    src_indices = edge_agg["Source IP"].map(ip_to_idx).values
    dst_indices = edge_agg["Destination IP"].map(ip_to_idx).values

    edge_index = torch.tensor(
        np.stack([src_indices, dst_indices], axis=0),
        dtype=torch.long
    )

    edge_attr = torch.tensor(
        edge_agg[EDGE_FEATURE_COLS].values.astype(float),
        dtype=torch.float
    )

    # Self-loops: every node gets an edge to itself
    n_nodes   = len(ip_to_idx)
    loop_idx  = torch.arange(n_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    loop_attr = torch.zeros((n_nodes, len(EDGE_FEATURE_COLS)), dtype=torch.float)

    edge_index = torch.cat([edge_index, loop_idx], dim=1)
    edge_attr  = torch.cat([edge_attr,  loop_attr], dim=0)

    return edge_index, edge_attr


# =========================
# TARGET (NODE-LEVEL)
# target: "Flow Bytes/s" to avoid input = target leakage.
# "Flow IAT Mean" was previously both an input feature and the target.
# =========================
def build_node_targets(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    Target: mean Flow Bytes/s per source node.
    Shape: [num_nodes, 1]

    Only source IPs receive a meaningful target value.
    Destination-only nodes get 0 and are excluded via train_mask.
    """
    n_nodes    = len(ip_to_idx)
    target_agg = df.groupby("Source IP")["Flow Bytes/s"].mean()

    targets = np.zeros(n_nodes)
    for ip, val in target_agg.items():
        if ip in ip_to_idx:
            targets[ip_to_idx[ip]] = val

    return torch.tensor(targets, dtype=torch.float).unsqueeze(1)


# =========================
# TARGET SCALER
# Optional but recommended: normalizes the target to zero mean / unit variance.
# Improves training stability, especially when Flow Bytes/s has a wide range.
# Remember to inverse_transform predictions before computing final metrics.
# =========================
def fit_target_scaler(y: torch.Tensor) -> Tuple[torch.Tensor, StandardScaler]:
    """
    Fit a StandardScaler on the target vector and apply it.
    Only call this on the train split.
    """
    scaler   = StandardScaler()
    y_scaled = scaler.fit_transform(y.numpy())
    return torch.tensor(y_scaled, dtype=torch.float), scaler


def apply_target_scaler(y: torch.Tensor, scaler: StandardScaler) -> torch.Tensor:
    y_scaled = scaler.transform(y.numpy())
    return torch.tensor(y_scaled, dtype=torch.float)


def inverse_target_scaler(y: torch.Tensor, scaler: StandardScaler) -> torch.Tensor:
    """
    Inverse transform scaled predictions back to original Bytes/s scale.
    Use this on model output before computing MAE/RMSE.
    """
    y_orig = scaler.inverse_transform(y.detach().numpy())
    return torch.tensor(y_orig, dtype=torch.float)


# =========================
# TRAIN MASK
# =========================
def build_train_mask(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    True for nodes that appear at least once as a source IP
    (i.e., they have a meaningful target value).
    """
    n_nodes = len(ip_to_idx)
    mask    = torch.zeros(n_nodes, dtype=torch.bool)

    for ip in df["Source IP"].unique():
        if ip in ip_to_idx:
            mask[ip_to_idx[ip]] = True

    return mask


# =========================
# NODE FEATURE SCALER
# =========================
def fit_scaler(x: torch.Tensor) -> Tuple[torch.Tensor, StandardScaler]:
    """
    Fit a StandardScaler on the node feature matrix and apply it.
    Returns the scaled tensor and the fitted scaler for reuse on val/test.
    """
    scaler   = StandardScaler()
    x_scaled = scaler.fit_transform(x.numpy())
    return torch.tensor(x_scaled, dtype=torch.float), scaler


def apply_scaler(x: torch.Tensor, scaler: StandardScaler) -> torch.Tensor:
    x_scaled = scaler.transform(x.numpy())
    return torch.tensor(x_scaled, dtype=torch.float)


# =========================
# EDGE FEATURE SCALER
# edge features are now scaled separately from node features.
# =========================
def fit_edge_scaler(edge_attr: torch.Tensor) -> Tuple[torch.Tensor, StandardScaler]:
    """
    Fit a StandardScaler on edge features and apply it.
    """
    scaler      = StandardScaler()
    attr_scaled = scaler.fit_transform(edge_attr.numpy())
    return torch.tensor(attr_scaled, dtype=torch.float), scaler


def apply_edge_scaler(edge_attr: torch.Tensor, scaler: StandardScaler) -> torch.Tensor:
    attr_scaled = scaler.transform(edge_attr.numpy())
    return torch.tensor(attr_scaled, dtype=torch.float)


# =========================
# MAIN CONVERSION FUNCTION
# =========================
def df_to_graph(
    df: pd.DataFrame,
    ip_to_idx: dict,
    node_scaler: StandardScaler = None,
    edge_scaler: StandardScaler = None,
    target_scaler: StandardScaler = None,
    fit: bool = False,
) -> Tuple[Data, StandardScaler, StandardScaler, StandardScaler]:
    """
    Pandas DataFrame → PyTorch Geometric Data object.

    Args:
        df:             Preprocessed flow DataFrame
        ip_to_idx:      Global IP→index mapping (built on full dataset)
        node_scaler:    Pre-fitted node feature scaler (None if fit=True)
        edge_scaler:    Pre-fitted edge feature scaler (None if fit=True)
        target_scaler:  Pre-fitted target scaler (None if fit=True)
        fit:            If True, fits all scalers on this df (train split only)

    Returns:
        data:           PyG Data object
        node_scaler:    Fitted node scaler
        edge_scaler:    Fitted edge scaler
        target_scaler:  Fitted target scaler
    """
    x                     = build_node_features(df, ip_to_idx)
    edge_index, edge_attr = build_edges(df, ip_to_idx)
    y                     = build_node_targets(df, ip_to_idx)
    mask                  = build_train_mask(df, ip_to_idx)

    if fit:
        x,         node_scaler   = fit_scaler(x)
        edge_attr, edge_scaler   = fit_edge_scaler(edge_attr)
        y,         target_scaler = fit_target_scaler(y)
    else:
        if node_scaler is not None:
            x = apply_scaler(x, node_scaler)
        if edge_scaler is not None:
            edge_attr = apply_edge_scaler(edge_attr, edge_scaler)
        if target_scaler is not None:
            y = apply_target_scaler(y, target_scaler)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        train_mask=mask,
        num_nodes=len(ip_to_idx),
    )

    return data, node_scaler, edge_scaler, target_scaler


# =========================
# PIPELINE: CSV → 3 GRAPHS
# =========================
def build_graph_splits(data_path: str):
    """
    Full pipeline: from CSV loading to graph objects.

    Returns:
        train_data, val_data, test_data: PyG Data objects
        ip_to_idx:                       IP → node index mapping
        node_scaler:                     Fitted node feature scaler
        edge_scaler:                     Fitted edge feature scaler
        target_scaler:                   Fitted target scaler
    """
    print("Preprocessing CSV...")
    df = preprocess(data_path)

    print("Time-based split...")
    train_df, val_df, test_df = time_based_split(df)

    # Global IP index: must be built on the full dataset, not per split
    print("Building global IP index...")
    ip_to_idx = build_ip_index(df)
    print(f"  Total unique IPs (nodes): {len(ip_to_idx)}")

    print("Converting splits to graphs...")
    train_data, node_scaler, edge_scaler, target_scaler = df_to_graph(train_df, ip_to_idx, fit=True)
    val_data,   _, _, _  = df_to_graph(val_df,  ip_to_idx, node_scaler=node_scaler, edge_scaler=edge_scaler, target_scaler=target_scaler)
    test_data,  _, _, _  = df_to_graph(test_df, ip_to_idx, node_scaler=node_scaler, edge_scaler=edge_scaler, target_scaler=target_scaler)

    print("Done.")
    return train_data, val_data, test_data, ip_to_idx, node_scaler, edge_scaler, target_scaler


# =========================
# VALIDATION
# =========================
def validate_graph(data: Data, split_name: str = ""):
    """
    Basic sanity checks: shape consistency, NaN/Inf detection.
    """
    tag = f"[{split_name.upper()}]" if split_name else ""
    print(f"\n{tag} Graph validation:")
    print(f"  Nodes:          {data.num_nodes}")
    print(f"  Edges:          {data.num_edges}")
    print(f"  Node feat dim:  {data.x.shape[1]}")
    print(f"  Edge feat dim:  {data.edge_attr.shape[1]}")
    print(f"  Target shape:   {data.y.shape}")
    print(f"  Train mask:     {data.train_mask.sum().item()} / {data.num_nodes} nodes")

    assert data.x.shape[0] == data.num_nodes,  "Node feature matrix row count mismatch!"
    assert data.y.shape[0] == data.num_nodes,  "Target vector length mismatch!"
    assert not torch.isnan(data.x).any(),      "NaN detected in node features!"
    assert not torch.isinf(data.x).any(),      "Inf detected in node features!"
    assert not torch.isnan(data.y).any(),      "NaN detected in targets!"
    assert not torch.isnan(data.edge_attr).any(), "NaN detected in edge features!"

    print(f"  Validation passed.")


# =========================
# DEBUG / RUN
# =========================
if __name__ == "__main__":
    DATA_PATH = "data.csv"

    train_data, val_data, test_data, ip_to_idx, node_scaler, edge_scaler, target_scaler = build_graph_splits(DATA_PATH)

    validate_graph(train_data, "train")
    validate_graph(val_data,   "val")
    validate_graph(test_data,  "test")

    print(train_data.y.mean(), train_data.y.std())
    print(train_data.x.mean(), train_data.x.std())