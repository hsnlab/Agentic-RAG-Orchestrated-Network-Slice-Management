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

    print(f"\n[{split_name.upper()} RESULTS]")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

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

    print("Building node-level dataset...")
    node_df = build_node_dataset(df)

    print("Splitting dataset...")
    train_df, val_df, test_df = time_based_split(node_df)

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