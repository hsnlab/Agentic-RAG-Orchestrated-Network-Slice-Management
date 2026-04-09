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
        "Flow Bytes/s": "mean",
        "Flow Packets/s": "mean",
        "Flow IAT Mean": "mean",
        "Flow IAT Std": "mean",
        "Active Mean": "mean",
        "Idle Mean": "mean"
    }).rename(columns=lambda x: f"src_{x}")

    src_agg["src_flow_count"] = df.groupby("Source IP").size()

    # Destination side aggregation
    dst_agg = df.groupby("Destination IP").agg({
        "Flow Bytes/s": "mean",
        "Flow Packets/s": "mean",
        "Flow IAT Mean": "mean",
        "Flow IAT Std": "mean",
        "Active Mean": "mean",
        "Idle Mean": "mean"
    }).rename(columns=lambda x: f"dst_{x}")

    dst_agg["dst_flow_count"] = df.groupby("Destination IP").size()

    # Inex standardization
    src_agg.index.name = "IP"
    dst_agg.index.name = "IP"

    # Linking
    node_df = pd.concat([src_agg, dst_agg], axis=1)

    # Missing values (only source/destination)
    node_df.fillna(0, inplace=True)

    return node_df.reset_index()


# Target
def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Target: Flow IAT Mean value on node-level in the next timewindow
    """

    df = df.copy()

    # Simple version
    target = df.groupby("Source IP")["Flow IAT Mean"].mean()

    target = target.rename("target")

    target.index.name = "IP"

    return target.reset_index()


# Creating node dataset
def build_node_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full node-level dataset:
    - feature-s
    - target
    """

    features = aggregate_node_features(df)
    target = create_target(df)

    # Merge
    dataset = pd.merge(features, target, on="IP", how="inner")

    return dataset


# --- Train / Val / Test split ---
def time_based_split(df: pd.DataFrame, train_ratio=0.8, val_ratio=0.1):
    """
    data split (by time)
    |-----------------------------------------TRAIN----------------------------------------|---TEST---|---VAL---|
    T0                                                                                     T1         T2        T3
    """

    n = len(df)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    return train, val, test


# Feature/target separation
def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=["IP", "target"])
    y = df["target"]

    return X, y


# Debug/Run
if __name__ == "__main__":
    from preprocessing import preprocess
    from features import build_node_dataset

    path = "data.csv"

    df = preprocess(path)

    node_dataset = build_node_dataset(df)

    print(node_dataset["target"].describe())

    print("Node dataset shape:", node_dataset.shape)
    print(node_dataset.head())

    train, val, test = time_based_split(node_dataset)

    print("Train:", train.shape)
    print("Val:", val.shape)
    print("Test:", test.shape)
