import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from gnn_config import validate
from preprocessing import preprocess
from features import (
    create_windowed_dataset,
    split_windowed_dataset,
    split_X_y,
)


# =========================
# MODEL TRAINING
# =========================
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


# =========================
# EVALUATION
# =========================
def evaluate(model, X, y, split_name="test"):
    y_pred = model.predict(X)

    mae    = mean_absolute_error(y, y_pred)
    rmse   = np.sqrt(mean_squared_error(y, y_pred))
    r2     = r2_score(y, y_pred)
    medae  = np.median(np.abs(y_pred - y))
    p95    = np.percentile(np.abs(y_pred - y), 95)
    y_mean = np.mean(y)

    mae_pct  = (mae  / y_mean) * 100 if y_mean > 0 else float("nan")
    rmse_pct = (rmse / y_mean) * 100 if y_mean > 0 else float("nan")

    print(f"\n[{split_name.upper()} RESULTS]")
    print(f"  MAE:      {mae:.2f} Bytes/s  ({mae_pct:.1f}% of mean)")
    print(f"  RMSE:     {rmse:.2f} Bytes/s  ({rmse_pct:.1f}% of mean)")
    print(f"  R²:       {r2:.4f}")
    print(f"  Median AE:{medae:.2f} Bytes/s")
    print(f"  P95:      {p95:.2f} Bytes/s")

    if split_name.lower() == "test":
        y_std = np.std(y)
        y_min = np.min(y)
        y_max = np.max(y)
        print(f"\n  Target scale (Flow Bytes/s):")
        print(f"    Mean: {y_mean:.2f}")
        print(f"    Std:  {y_std:.2f}")
        print(f"    Min:  {y_min:.2f}")
        print(f"    Max:  {y_max:.2f}")
        print(f"\n  Interpretation:")
        if mae_pct < 5:
            print(f"    MAE {mae_pct:.1f}% of mean -> Excellent")
        elif mae_pct < 15:
            print(f"    MAE {mae_pct:.1f}% of mean -> Good")
        elif mae_pct < 30:
            print(f"    MAE {mae_pct:.1f}% of mean -> Acceptable")
        else:
            print(f"    MAE {mae_pct:.1f}% of mean -> Weak")

    return mae, rmse, r2, medae, p95


# =========================
# FEATURE SCALING
# =========================
def scale_features(X_train, X_val, X_test):
    scaler         = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled   = scaler.transform(X_val)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_val_scaled, X_test_scaled


# =========================
# WINDOWED PIPELINE
# =========================
def run_pipeline(data_path, model_type="rf", window_size=1250):
    """
    Windowed baseline pipeline — eliminates target leakage.

    Features come from window t, target from window t+1.
    Multiple windows are concatenated for train/val/test.

    Args:
        data_path:   path to preprocessed CSV
        model_type:  'rf' or 'linear'
        window_size: number of flows per window
    """
    print(f"Active dataset: {data_path}")
    print(f"Window size:    {window_size} flows")

    print("Loading and preprocessing data...")
    df = preprocess(data_path)
    print(f"  Total flows: {len(df)}")

    print("Creating windowed dataset...")
    windows = create_windowed_dataset(df, window_size=window_size)
    print(f"  Total windows: {len(windows)}")

    if len(windows) < 3:
        raise ValueError(
            f"Not enough windows ({len(windows)}) for train/val/test split. "
            f"Reduce window_size or use more data."
        )

    train_windows, val_windows, test_windows = split_windowed_dataset(windows)
    print(f"  Train: {len(train_windows)} windows")
    print(f"  Val:   {len(val_windows)} windows")
    print(f"  Test:  {len(test_windows)} windows")

    # Concatenate windows into single DataFrames
    train_df = pd.concat(train_windows, ignore_index=True)
    val_df   = pd.concat(val_windows,   ignore_index=True)
    test_df  = pd.concat(test_windows,  ignore_index=True)

    X_train, y_train = split_X_y(train_df)
    X_val,   y_val   = split_X_y(val_df)
    X_test,  y_test  = split_X_y(test_df)

    print(f"\n  Train samples: {len(X_train)}")
    print(f"  Val samples:   {len(X_val)}")
    print(f"  Test samples:  {len(X_test)}")

    print("\nScaling features...")
    X_train, X_val, X_test = scale_features(X_train, X_val, X_test)

    print(f"Training model: {model_type}")
    model = train_model(X_train, y_train, model_type)

    evaluate(model, X_train, y_train, "train")
    evaluate(model, X_val,   y_val,   "validation")
    evaluate(model, X_test,  y_test,  "test")

    # print(y_test.describe())
    print(f"Std/Mean ratio: {y_test.std()/y_test.mean():.3f}")
    return model


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    data_path = validate()
    run_pipeline(data_path, model_type="rf", window_size= 750)
    