import pandas as pd
import numpy as np


# Node feature aggregation
def aggregate_node_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Making node-level features from flow dataset.
    Node = IP address
    """
    df = df.copy()

    # Source side aggregation
    src_agg = df.groupby("Source IP").agg({
        "Flow Bytes/s":   "mean",
        "Flow Packets/s": "mean",
        "Flow IAT Mean":  "mean",
        "Flow IAT Std":   "mean",
        "Active Mean":    "mean",
        "Idle Mean":      "mean"
    }).rename(columns=lambda x: f"src_{x}")

    src_agg["src_flow_count"] = df.groupby("Source IP").size()

    # Destination side aggregation
    dst_agg = df.groupby("Destination IP").agg({
        "Flow Bytes/s":   "mean",
        "Flow Packets/s": "mean",
        "Flow IAT Mean":  "mean",
        "Flow IAT Std":   "mean",
        "Active Mean":    "mean",
        "Idle Mean":      "mean"
    }).rename(columns=lambda x: f"dst_{x}")

    dst_agg["dst_flow_count"] = df.groupby("Destination IP").size()

    src_agg.index.name = "IP"
    dst_agg.index.name = "IP"

    node_df = pd.concat([src_agg, dst_agg], axis=1)
    node_df.fillna(0, inplace=True)

    return node_df.reset_index()


# Target
def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Target: mean Flow Bytes/s per source node.
    """
    df     = df.copy()
    target = df.groupby("Source IP")["Flow Bytes/s"].mean()
    target = target.rename("target")
    target.index.name = "IP"
    return target.reset_index()


# Creating node dataset
def build_node_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full node-level dataset: features + target.
    """
    features = aggregate_node_features(df)
    target   = create_target(df)
    dataset  = pd.merge(features, target, on="IP", how="inner")
    return dataset


# Train / Val / Test split
def time_based_split(df: pd.DataFrame, train_ratio=0.8, val_ratio=0.1):
    """
    Data split (by time):
    |--------------------TRAIN--------------------|---VAL---|---TEST---|
    T0                                           T1        T2         T3
    """
    n         = len(df)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val   = df.iloc[train_end:val_end]
    test  = df.iloc[val_end:]

    return train, val, test


# Feature/target separation
def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=["IP", "target"])
    y = df["target"]
    return X, y


# Debug/Run
if __name__ == "__main__":
    from gnn_config import validate
    from preprocessing import preprocess

    path = validate()
    df   = preprocess(path)

    node_dataset = build_node_dataset(df)

    print("Node dataset shape:", node_dataset.shape)
    print(node_dataset["target"].describe())
    print(node_dataset.head())

    train, val, test = time_based_split(node_dataset)
    print("Train:", train.shape)
    print("Val:  ", val.shape)
    print("Test: ", test.shape)


# =========================
# WINDOWED DATASET
# =========================
def create_windowed_dataset(df: pd.DataFrame,
                            window_size: int = 1000) -> list:
    """
    Creates (feature_df, target_series) pairs from time-ordered flows.

    Each pair consists of:
        - feature_df: node-level aggregated stats from window t
        - target:     mean Flow Bytes/s per source IP from window t+1

    This eliminates target leakage — features and target come from
    different time windows.

    Args:
        df:          preprocessed flow DataFrame (time-ordered)
        window_size: number of flows per window

    Returns:
        list of (feature_df, target_series) tuples
    """
    windows = []
    n       = len(df)

    for i in range(0, n - window_size, window_size):
        current = df.iloc[i           : i + window_size]
        next_w  = df.iloc[i+window_size : i + 2*window_size]

        if len(next_w) < window_size:
            break

        # Features: current window node-level aggregation
        features = aggregate_node_features(current)

        # Target: NEXT window Flow Bytes/s per source IP
        target = (
            next_w.groupby("Source IP")["Flow Bytes/s"]
            .mean()
            .rename("target")
        )
        target.index.name = "IP"
        target = target.reset_index()

        # Merge — only nodes present in both windows get a target
        dataset = pd.merge(features, target, on="IP", how="inner")

        if len(dataset) > 0:
            windows.append(dataset)

    return windows


def split_windowed_dataset(windows: list,
                           train_ratio: float = 0.8,
                           val_ratio:   float = 0.1) -> tuple:
    """
    Splits windowed dataset into train/val/test by time order.

    Args:
        windows:     list of DataFrames from create_windowed_dataset()
        train_ratio: fraction of windows for training
        val_ratio:   fraction of windows for validation

    Returns:
        train_windows, val_windows, test_windows (lists of DataFrames)
    """
    n         = len(windows)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))

    return (
        windows[:train_end],
        windows[train_end:val_end],
        windows[val_end:]
    )