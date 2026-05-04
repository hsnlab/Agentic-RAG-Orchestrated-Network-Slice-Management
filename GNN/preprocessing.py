import pandas as pd
import numpy as np


# Used features
# "Fwd IAT Mean" removed — correlation with "Flow IAT Mean" = 1.0 (redundant)
NUMERICAL_FEATURES = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Bwd IAT Mean",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std"
]

# Features with high zero ratio — used for imputation and row filtering
HIGH_ZERO_FEATURES = [
    "Flow IAT Mean",
    "Flow IAT Std",
    "Idle Mean",
    "Idle Std",
]

# Threshold: rows with more than this fraction of zeros are dropped
ZERO_ROW_THRESHOLD = 0.5

CATEGORICAL_FEATURES = [
    "Protocol"
]

STRUCTURAL_COLUMNS = [
    "Source IP",
    "Destination IP"
]

PORT_COLUMNS = [
    "Source Port",
    "Destination Port"
]

# IANA standard port categories
# 0–1023:      well-known (system ports) — HTTP, DNS, SSH etc.
# 1024–49151:  registered ports          — application specific
# 49152–65535: dynamic/ephemeral         — client-side generated
PORT_BINS   = [0, 1023, 49151, 65535]
PORT_LABELS = [0, 1, 2]  # 0=well-known, 1=registered, 2=dynamic


# Loading data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


# Data cleaning
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    df.drop_duplicates(inplace=True)
    return df


# C: Row filtering — drop rows where too many features are zero
def filter_sparse_rows(df: pd.DataFrame,
                       threshold: float = ZERO_ROW_THRESHOLD) -> pd.DataFrame:
    """
    Remove rows where more than `threshold` fraction of
    HIGH_ZERO_FEATURES are zero. These rows carry little information.
    """
    df       = df.copy()
    cols     = [c for c in HIGH_ZERO_FEATURES if c in df.columns]
    zero_frac = (df[cols] == 0).mean(axis=1)
    return df[zero_frac <= threshold]


# B: Imputation — replace remaining zeros with column median
def impute_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace zeros in HIGH_ZERO_FEATURES with the column median.
    Applied after sparse row filtering so median is not skewed by zeros.
    """
    df   = df.copy()
    cols = [c for c in HIGH_ZERO_FEATURES if c in df.columns]
    for col in cols:
        median = df[col][df[col] != 0].median()
        if pd.notna(median):
            df[col] = df[col].replace(0, median)
    return df


# Outlier filtering
def remove_negatives(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    num_cols = [c for c in NUMERICAL_FEATURES if c in df.columns]
    for col in num_cols:
        df = df[df[col] >= 0]
    return df


def iqr_filter(df: pd.DataFrame, col: str = "Flow Bytes/s",
               factor: float = 3.0) -> pd.DataFrame:
    df   = df.copy()
    Q1   = df[col].quantile(0.25)
    Q3   = df[col].quantile(0.75)
    IQR  = Q3 - Q1
    lo   = Q1 - factor * IQR
    hi   = Q3 + factor * IQR
    return df[(df[col] >= lo) & (df[col] <= hi)]


# Subnet aggregation
def aggregate_to_subnet(df: pd.DataFrame,
                        prefix_length: int = 24) -> pd.DataFrame:
    """
    Aggregates IP addresses to subnet level to reduce node count
    and increase graph density (higher node degree).

    Example with prefix_length=24 (/24):
        192.168.1.1   →  192.168.1.0
        192.168.1.254 →  192.168.1.0  (same node!)
        192.168.2.1   →  192.168.2.0  (different subnet)

    Effect on graph:
        Before: 254 isolated nodes, degree=1
        After:  1 node with degree=254 → GNN message passing works

    Args:
        prefix_length: subnet mask bits (16=/16, 24=/24, default=24)
    """
    df = df.copy()

    keep_octets = prefix_length // 8  # e.g. 24 → 3 octets

    def to_subnet(ip: str) -> str:
        try:
            parts = str(ip).split(".")
            subnet_parts = parts[:keep_octets] + ["0"] * (4 - keep_octets)
            return ".".join(subnet_parts)
        except Exception:
            return ip

    df["Source IP"]      = df["Source IP"].apply(to_subnet)
    df["Destination IP"] = df["Destination IP"].apply(to_subnet)

    return df


# Feature selection
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    # Port columns are optional — included only if present in the dataset
    port_cols = [c for c in PORT_COLUMNS if c in df.columns]
    columns   = STRUCTURAL_COLUMNS + NUMERICAL_FEATURES + port_cols + CATEGORICAL_FEATURES
    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")
    return df[columns].copy()


def categorize_port(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces Source Port and Destination Port with categorical values:
        0 = well-known  (0–1023)
        1 = registered  (1024–49151)
        2 = dynamic     (49152–65535)

    Only applied if port columns are present in the dataframe.
    """
    df = df.copy()
    for col in PORT_COLUMNS:
        if col in df.columns:
            df[col] = pd.cut(
                df[col].clip(0, 65535).astype(int),
                bins   = [-1, 1023, 49151, 65535],
                labels = [0, 1, 2],
                right  = True
            ).astype(int)
    return df


# Protocol encoding
def encode_protocol(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = pd.get_dummies(df, columns=["Protocol"], prefix="Protocol")
    return df


# Preprocessing pipeline
def preprocess(path: str,
               filter_outliers: bool = True,
               subnet_aggregation: bool = False,
               subnet_prefix: int = 24) -> pd.DataFrame:
    """
    - load
    - clean
    - outlier filtering (optional, default: True)
    - subnet aggregation (optional, default: True)
    - sparse row filtering (C)
    - zero imputation (B)
    - feature selection
    - port categorization
    - protocol encoding

    Args:
        filter_outliers:    remove negatives and IQR outliers
        subnet_aggregation: aggregate IPs to subnet level (/24 by default)
        subnet_prefix:      subnet mask bits (16=/16, 24=/24)
    """
    df = load_data(path)
    df = clean_data(df)
    if filter_outliers:
        df = remove_negatives(df)
        df = iqr_filter(df)
    if subnet_aggregation:
        df = aggregate_to_subnet(df, prefix_length=subnet_prefix)
    df = filter_sparse_rows(df)
    df = impute_zeros(df)
    df = select_features(df)
    df = categorize_port(df)
    df = encode_protocol(df)
    return df


# Debug/Run
if __name__ == "__main__":
    from config import validate
    path = validate()

    df = preprocess(path)

    print("Preprocessing done.")
    print("Shape:", df.shape)
    print(f"Unique Source IPs:      {df['Source IP'].nunique()}")
    print(f"Unique Destination IPs: {df['Destination IP'].nunique()}")
    print(f"Total unique nodes:     {pd.concat([df['Source IP'], df['Destination IP']]).nunique()}")
    print(df.head())