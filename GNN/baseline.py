import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

from config import validate
from preprocessing import preprocess
from features import build_node_dataset, time_based_split, split_X_y


# Model training
def train_model(X_train, y_train, model_type="rf"):
    if model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
    elif model_type == "linear":
        model = LinearRegression()
    else:
        raise ValueError("Unknown model type")

    model.fit(X_train, y_train)
    return model


# Evaluation
def evaluate(model, X, y, split_name="test"):
    y_pred = model.predict(X)

    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))

    y_mean   = np.mean(y)
    y_std    = np.std(y)
    y_min    = np.min(y)
    y_max    = np.max(y)
    mae_pct  = (mae  / y_mean) * 100 if y_mean > 0 else float("nan")
    rmse_pct = (rmse / y_mean) * 100 if y_mean > 0 else float("nan")

    print(f"\n[{split_name.upper()} RESULTS]")
    print(f"  MAE:  {mae:.2f} Bytes/s  ({mae_pct:.1f}% of mean)")
    print(f"  RMSE: {rmse:.2f} Bytes/s  ({rmse_pct:.1f}% of mean)")

    if split_name.lower() == "test":
        print(f"\n  Target scale (Flow Bytes/s):")
        print(f"    Mean: {y_mean:.2f}")
        print(f"    Std:  {y_std:.2f}")
        print(f"    Min:  {y_min:.2f}")
        print(f"    Max:  {y_max:.2f}")
        print(f"\n  Interpretation:")
        if mae_pct < 5:
            print(f"    MAE {mae_pct:.1f}% of mean → Excellent")
        elif mae_pct < 15:
            print(f"    MAE {mae_pct:.1f}% of mean → Good")
        elif mae_pct < 30:
            print(f"    MAE {mae_pct:.1f}% of mean → Acceptable")
        else:
            print(f"    MAE {mae_pct:.1f}% of mean → Weak")

    return mae, rmse


# Feature scaling
def scale_features(X_train, X_val, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled


# Main pipeline
def run_pipeline(data_path, model_type="rf"):
    print(f"Active dataset: {data_path}")

    print("Loading and preprocessing data...")
    df = preprocess(data_path)

    # Flow-level split first — same as GNN pipeline
    # This ensures both models see the exact same train/val/test flows
    print("Splitting dataset (flow level)...")
    train_flow, val_flow, test_flow = time_based_split(df)

    # Aggregate to node level from each split separately
    print("Building node-level dataset per split...")
    train_df = build_node_dataset(train_flow)
    val_df   = build_node_dataset(val_flow)
    test_df  = build_node_dataset(test_flow)

    X_train, y_train = split_X_y(train_df)
    X_val,   y_val   = split_X_y(val_df)
    X_test,  y_test  = split_X_y(test_df)

    print("Scaling features...")
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    print(f"Training model: {model_type}")
    model = train_model(X_train, y_train, model_type)

    evaluate(model, X_train, y_train, "train")
    evaluate(model, X_val,   y_val,   "validation")
    evaluate(model, X_test,  y_test,  "test")

    return model


# Main
if __name__ == "__main__":
    data_path = validate()
    run_pipeline(data_path, model_type="rf")