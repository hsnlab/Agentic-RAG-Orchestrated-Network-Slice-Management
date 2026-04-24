import pandas as pd
import numpy as np


# Used features
NUMERICAL_FEATURES = [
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
    "Idle Std"
]

CATEGORICAL_FEATURES = [
    "Protocol"
]

STRUCTURAL_COLUMNS = [
    "Source IP",
    "Destination IP"
]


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


# Feature selection
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    columns = STRUCTURAL_COLUMNS + NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")
    return df[columns].copy()


# Protocol encoding
def encode_protocol(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = pd.get_dummies(df, columns=["Protocol"], prefix="Protocol")
    return df


# Preprocessing pipeline
def preprocess(path: str, filter_outliers: bool = True) -> pd.DataFrame:
    """
    - load
    - clean
    - outlier filtering (optional, default: True)
    - feature selection
    - encoding
    """
    df = load_data(path)
    df = clean_data(df)
    if filter_outliers:
        df = remove_negatives(df)
        df = iqr_filter(df)
    df = select_features(df)
    df = encode_protocol(df)
    return df


# Debug/Run
if __name__ == "__main__":
    from config import validate
    path = validate()

    df = preprocess(path)

    print("Preprocessing done.")
    print("Shape:", df.shape)
    print(df.head())