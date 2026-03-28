import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader
from sklearn.preprocessing import StandardScaler
from typing import Tuple

from preprocessing import preprocess
from features import time_based_split


# =========================
# NODE FEATURE COLUMNS
# (after preprocessing these stay numeric)
# =========================
NODE_FEATURE_COLS = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
]

EDGE_FEATURE_COLS = [
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow Duration",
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
# =========================
def build_node_features(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    Node feature matrix: aggregated statistics for each IP. 
    
    Aggregation: the mean of means of the source and target sides together.
    Shape: [num_nodes, num_node_features]
    """
    n_nodes = len(ip_to_idx)
    n_feats = len(NODE_FEATURE_COLS)

    # Akumulátor: összeg + darabszám
    feat_sum = np.zeros((n_nodes, n_feats))
    feat_cnt = np.zeros(n_nodes)

    for _, row in df.iterrows():
        src_idx = ip_to_idx[row["Source IP"]]
        dst_idx = ip_to_idx[row["Destination IP"]]

        feat_vals = row[NODE_FEATURE_COLS].values.astype(float)

        feat_sum[src_idx] += feat_vals
        feat_cnt[src_idx] += 1

        feat_sum[dst_idx] += feat_vals
        feat_cnt[dst_idx] += 1

    # Osztás nullával való védelem
    feat_cnt = np.where(feat_cnt == 0, 1, feat_cnt)
    node_features = feat_sum / feat_cnt[:, None]

    return torch.tensor(node_features, dtype=torch.float)


# =========================
# EDGE INDEX + EDGE FEATURES
# =========================
def build_edges(df: pd.DataFrame, ip_to_idx: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Structure of the edge list and the edge feature matrix. 
    
    Directed graph: src → dst for each flow.
    edge_index shape: [2, num_edges]
    edge_attr shape:  [num_edges, num_edge_features]
    """
    src_indices = df["Source IP"].map(ip_to_idx).values
    dst_indices = df["Destination IP"].map(ip_to_idx).values

    edge_index = torch.tensor(
        np.stack([src_indices, dst_indices], axis=0),
        dtype=torch.long
    )

    edge_attr = torch.tensor(
        df[EDGE_FEATURE_COLS].values.astype(float),
        dtype=torch.float
    )

    return edge_index, edge_attr


# =========================
# TARGET (NODE-LEVEL)
# =========================
def build_node_targets(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    Target: Flow IAT Mean average per node (based on source IP). 
    Shape: [num_nodes, 1] 
    
    There is a target value only for source IPs; destination IPs are given 0. 
    (In the case of GNN teaching, only the loss of the source nodes is calculated.)
    """
    n_nodes = len(ip_to_idx)
    target_sum = np.zeros(n_nodes)
    target_cnt = np.zeros(n_nodes)

    for _, row in df.iterrows():
        src_idx = ip_to_idx[row["Source IP"]]
        target_sum[src_idx] += row["Flow IAT Mean"]
        target_cnt[src_idx] += 1

    target_cnt = np.where(target_cnt == 0, 1, target_cnt)
    targets = target_sum / target_cnt

    return torch.tensor(targets, dtype=torch.float).unsqueeze(1)


# =========================
# TRAIN MASK
# =========================
def build_train_mask(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    """
    Only nodes that have received True at least once they are listed as sources (they have a meaningful target).
    """
    n_nodes = len(ip_to_idx)
    mask = torch.zeros(n_nodes, dtype=torch.bool)

    for ip in df["Source IP"].unique():
        if ip in ip_to_idx:
            mask[ip_to_idx[ip]] = True

    return mask


# =========================
# SCALER (node feature normalization)
# =========================
def fit_scaler(x: torch.Tensor) -> Tuple[torch.Tensor, StandardScaler]:
    """
    Fitting and applying a StandardScaler to the node feature matrix.
    The cell is returned so that it can be applied to val/test.
    """
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x.numpy())
    return torch.tensor(x_scaled, dtype=torch.float), scaler


def apply_scaler(x: torch.Tensor, scaler: StandardScaler) -> torch.Tensor:
    x_scaled = scaler.transform(x.numpy())
    return torch.tensor(x_scaled, dtype=torch.float)


# =========================
# MAIN CONVERSION FUNCTION
# =========================
def df_to_graph(
    df: pd.DataFrame,
    ip_to_idx: dict,
    scaler: StandardScaler = None,
    fit: bool = False,
) -> Tuple[Data, StandardScaler]:
    """
    Pandas DataFrame → PyTorch Geometric Data object.
    Args: 
        df: Preprocessed flow DataFrame
        ip_to_idx: Global IP→index mapping (built on a full dataset)
        scaler: If None and fit=True, it will fit a new cell
        fit: If True, it will fit the cell on this df
        
    Returns:
        data: PyG Data object 
        scaler: Matched (or passed) scaler
    """
    x = build_node_features(df, ip_to_idx)
    edge_index, edge_attr = build_edges(df, ip_to_idx)
    y = build_node_targets(df, ip_to_idx)
    mask = build_train_mask(df, ip_to_idx)

    # Normalization
    if fit:
        x, scaler = fit_scaler(x)
    elif scaler is not None:
        x = apply_scaler(x, scaler)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=y,
        train_mask=mask,
        num_nodes=len(ip_to_idx),
    )

    return data, scaler


# =========================
# PIPELINE: CSV → 3 GRAPH
# =========================
def build_graph_splits(data_path: str):
    """
    Teljes pipeline: CSV betöltéstől graph objektumokig.

    Returns:
        train_data, val_data, test_data: PyG Data objektumok
        ip_to_idx:                       IP → node index mapping
        scaler:                          Illesztett feature scaler
    """
    print("Preprocessing CSV...")
    df = preprocess(data_path)

    print("Time-based split...")
    train_df, val_df, test_df = time_based_split(df)

    # Global IP index: uniform for all splits!
    print("Building global IP index...")
    ip_to_idx = build_ip_index(df)
    print(f"  Total unique IPs (nodes): {len(ip_to_idx)}")

    print("Converting splits to graphs...")
    train_data, scaler = df_to_graph(train_df, ip_to_idx, fit=True)
    val_data, _        = df_to_graph(val_df,   ip_to_idx, scaler=scaler)
    test_data, _       = df_to_graph(test_df,  ip_to_idx, scaler=scaler)

    print("Done.")
    return train_data, val_data, test_data, ip_to_idx, scaler


# =========================
# VALIDATION
# =========================
def validate_graph(data: Data, split_name: str = ""):
    """
    Basic sanitation: size consistency, NaN/Inf control.
    """
    tag = f"[{split_name.upper()}]" if split_name else ""
    print(f"\n{tag} Graph validation:")
    print(f"  Nodes:          {data.num_nodes}")
    print(f"  Edges:          {data.num_edges}")
    print(f"  Node feat dim:  {data.x.shape[1]}")
    print(f"  Edge feat dim:  {data.edge_attr.shape[1]}")
    print(f"  Target shape:   {data.y.shape}")
    print(f"  Train mask:     {data.train_mask.sum().item()} / {data.num_nodes} nodes")

    assert data.x.shape[0] == data.num_nodes, "Node feature matrices size different!"
    assert data.y.shape[0] == data.num_nodes, "Target vector size different!"
    assert not torch.isnan(data.x).any(),     "NaN within the node features!"
    assert not torch.isinf(data.x).any(),     "Inf within the node features!"
    assert not torch.isnan(data.y).any(),     "NaN in target!"

    print(f"Validation passed.")


# =========================
# DEBUG / RUN
# =========================
if __name__ == "__main__":
    DATA_PATH = "data.csv"

    train_data, val_data, test_data, ip_to_idx, scaler = build_graph_splits(DATA_PATH)

    validate_graph(train_data, "train")
    validate_graph(val_data,   "val")
    validate_graph(test_data,  "test")
