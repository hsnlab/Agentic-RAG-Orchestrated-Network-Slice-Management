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
    "Bwd IAT Std",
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


def load_data(path: str) -> pd.DataFrame:
    # Automatically detect separator: try ';' first, then ','. Or force ';' for your file.
    df = pd.read_csv(path, sep=',')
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


import ipaddress

def aggregate_to_subnet(df: pd.DataFrame, prefix_length: int = 24) -> pd.DataFrame:
    df = df.copy()
    def to_subnet(ip: str) -> str:
        try:
            net = ipaddress.ip_network(f"{ip}/{prefix_length}", strict=False)
            return str(net.network_address)
        except:
            return ip
    df["Source IP"] = df["Source IP"].apply(to_subnet)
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

# Log1p transform
def apply_log1p_target(df: pd.DataFrame, target_col: str = "Flow Bytes/s", fit: bool = True) -> pd.DataFrame:
    """
    Apply log1p transformation to target column.
    If fit=False, assume the column is already log-transformed? (but we apply anyway)
    For consistency, always apply.
    """
    df = df.copy()
    # Ensure non-negative (already true)
    df[target_col] = np.log1p(df[target_col])
    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename common variations to the expected names.
    """
    df = df.copy()
    rename_map = {
        "Flow Byts/s": "Flow Bytes/s",
        "Flow Pkts/s": "Flow Packets/s",
        "Src IP": "Source IP",
        "Dst IP": "Destination IP",
        "Src Port": "Source Port",
        "Dst Port": "Destination Port",
        # Add any other mismatches here
    }
    df.rename(columns=rename_map, inplace=True)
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
    df = standardize_column_names(df)

   """
    # For flows.csv test with real data
    # Ensure all expected numerical features exist (fill missing with 0)
    df = standardize_column_names(df)
    for col in NUMERICAL_FEATURES:
        if col not in df.columns:
            df[col] = 0.0
    """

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
    df = apply_log1p_target(df, target_col="Flow Bytes/s")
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