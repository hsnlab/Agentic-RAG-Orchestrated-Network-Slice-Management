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

    # Inf value handling
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Fill missing values
    df.fillna(0, inplace=True)

    # Remove duplicates
    df.drop_duplicates(inplace=True)

    return df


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

    # One-hot encoding
    df = pd.get_dummies(df, columns=["Protocol"], prefix="Protocol")

    return df


# Preprocessing pipeline
def preprocess(path: str) -> pd.DataFrame:
    """
    - load
    - clean
    - feature selection
    - encoding
    """

    df = load_data(path)
    df = clean_data(df)
    df = select_features(df)
    df = encode_protocol(df)

    return df


# Debug/Run
if __name__ == "__main__":
    path = "data.csv"

    df = preprocess(path)

    print("Preprocessing done.")
    print("Shape:", df.shape)
    print(df.head())