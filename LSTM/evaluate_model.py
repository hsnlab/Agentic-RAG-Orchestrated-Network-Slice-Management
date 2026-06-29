"""
evaluate_model.py  –  Test a saved TrafficLSTM checkpoint on new data
======================================================================
Runs the same FCM → WES → LSTM inference pipeline used during training,
computes all original metrics plus P95 absolute error, and saves plots.

Metrics
-------
  MSE    Mean Squared Error
  RMSE   Root Mean Squared Error
  MAE    Mean Absolute Error
  SE     Standard Error of residuals
  R      Pearson correlation coefficient
  P95    95th-percentile absolute error  ← added

Usage
-----
    python evaluate_model.py \\
        --model  outputs/finetuned_weights.pt \\
        --data   new_flows.csv \\
        --save-dir eval_outputs

    # Skip preprocessing (CSV already clean):
    python evaluate_model.py \\
        --model  outputs/pretrained_weights.pt \\
        --data   clean_flows.csv \\
        --no-preproc

    # From Python:
    from evaluate_model import evaluate_checkpoint
    metrics = evaluate_checkpoint(
        model_path = "outputs/finetuned_weights.pt",
        data_path  = "new_flows.csv",
    )
"""

from __future__ import annotations

import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error

import torch

# ── Locate network_traffic_model.py ──────────────────────────────────────────
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

from network_traffic_model import (
    TrafficLSTM,
    load_model,
    load_from_csv,
    generate_synthetic_traffic,
    _build_pn_norm,
    make_sequences,
    predict,
    _device,
)


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    """
    Compute and print all evaluation metrics.

    Matches the original evaluate() output exactly, with P95 added.
    """
    errors = np.abs(y_true - y_pred)
    mse    = float(mean_squared_error(y_true, y_pred))
    rmse   = float(np.sqrt(mse))
    mae    = float(mean_absolute_error(y_true, y_pred))
    se     = float(np.std(y_true - y_pred))
    r, _   = pearsonr(y_true.astype(float), y_pred.astype(float))
    p95    = float(np.percentile(errors, 95))

    print(f"\n{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  RMSE : {rmse:.6f}")
    print(f"  MAE  : {mae:.6f}")
    print(f"  SE   : {se:.6f}")
    print(f"  R    : {r * 100:.2f}%")
    print(f"  P95  : {p95:.6f}")

    return dict(mse=mse, rmse=rmse, mae=mae, se=se, r=r, p95=p95)


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, path: str) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {path}")


def plot_evaluation(
    raw_series: np.ndarray,
    Pn_norm: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
    save_dir: str,
    target_col: str = "Flow Bytes/s",
    label: str = "Evaluation",
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")
    errors = np.abs(y_true - y_pred)

    # 1 — Raw series + Pn_norm
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(raw_series, color="#2196F3", lw=0.8, alpha=0.85, label=target_col)
    axes[0].set_title(f"Input Series: {target_col}", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("Value")
    axes[0].legend()
    axes[1].plot(Pn_norm, color="#E91E63", lw=0.9,
                 label="FCM-WES Combined Predictor Pn (normalised)")
    axes[1].set_title("FCM + WES Preprocessing Output", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Sample index")
    axes[1].set_ylabel("Normalised [0–2]")
    axes[1].legend()
    plt.tight_layout()
    _save(fig, f"{save_dir}/01_series_and_pn.png")

    # 2 — Observed vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(y_true, label="Observed",  color="#2196F3", lw=0.9)
    axes[0].plot(y_pred, label="Predicted", color="#4CAF50", lw=0.9, alpha=0.8)
    axes[0].set_title(
        f"{label}  |  R={metrics['r']*100:.2f}%",
        fontsize=12, fontweight="bold"
    )
    axes[0].set_xlabel("Sample index")
    axes[0].set_ylabel("Normalised value")
    axes[0].legend()
    axes[1].plot(y_true - y_pred, color="#FF9800", lw=0.7, alpha=0.8)
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_title(
        f"Residuals  |  MSE={metrics['mse']:.4f}  RMSE={metrics['rmse']:.4f}",
        fontsize=11
    )
    axes[1].set_xlabel("Sample index")
    axes[1].set_ylabel("Error")
    plt.tight_layout()
    _save(fig, f"{save_dir}/02_predictions.png")

    # 3 — Regression plot
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, s=6, alpha=0.4, color="#3F51B5", label="Data")
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "k--", lw=1.2, label="Y=T")
    xs = np.linspace(lims[0], lims[1], 200)
    p  = np.poly1d(np.polyfit(y_true, y_pred, 1))
    ax.plot(xs, p(xs), color="red", lw=1.5, label="Fit")
    ax.set_title(f"Regression Plot  |  R={metrics['r']*100:.2f}%",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Target")
    ax.set_ylabel("Output")
    ax.legend(fontsize=9)
    plt.tight_layout()
    _save(fig, f"{save_dir}/03_regression.png")

    # 4 — Absolute error distribution + P95 marker
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(errors, bins=60, color="#9C27B0", alpha=0.75, edgecolor="white", lw=0.4)
    ax.axvline(metrics["p95"], color="#FF5722", lw=1.8, ls="--",
               label=f"P95 = {metrics['p95']:.4f}")
    ax.axvline(metrics["mae"], color="#2196F3", lw=1.8, ls="--",
               label=f"MAE = {metrics['mae']:.4f}")
    ax.set_title("Absolute Error Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Absolute Error")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    _save(fig, f"{save_dir}/04_error_distribution.png")

    # 5 — Metrics bar chart (matches training summary style)
    fig, ax = plt.subplots(figsize=(10, 5))
    names  = ["MSE", "RMSE", "MAE", "SE", "P95"]
    values = [metrics[k.lower()] for k in names]
    colors = ["#3F51B5", "#009688", "#FF5722", "#9C27B0", "#FFC107"]
    bars   = ax.bar(names, values, color=colors, alpha=0.85, width=0.5)
    ax.set_ylabel("Error value", fontsize=11)
    ax.set_title(f"Error Metrics — {label}", fontsize=13, fontweight="bold")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    _save(fig, f"{save_dir}/05_metrics_summary.png")

    print(f"\n✓ All plots saved to  {save_dir}/")


# ──────────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_checkpoint(
    model_path: str,
    data_path: str | None = None,
    *,
    target_col: str = "Flow Bytes/s",
    time_col: str | None = None,
    filter_outliers: bool = False,
    use_preprocessing: bool = True,
    n_clusters: int = 5,
    wes_alpha: float = 0.5,
    lookback: int = 24,
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    label: str = "Evaluation",
    save_dir: str = "eval_outputs",
    n_synthetic: int = 1254,
    seed: int = 42,
) -> dict:
    """
    Load a saved checkpoint and evaluate it on new data.

    Parameters
    ----------
    model_path       : Path to a .pt weights file saved by save_model().
    data_path        : CSV to evaluate on.  None → synthetic fallback.
    target_col       : Column to predict (must match what the model was trained on).
    time_col         : Timestamp column for chronological sorting.
    filter_outliers  : Pass to preprocessing pipeline.
    use_preprocessing: Run preprocessing.py before evaluation.
    n_clusters       : Must match the value used during training.
    wes_alpha        : Must match the value used during training.
    lookback         : Must match the value used during training.
    lstm_hidden      : Must match the architecture used during training.
    lstm_dropout     : Must match the architecture used during training.
    label            : Display label used in plots and printed output.
    save_dir         : Directory for output plots.
    n_synthetic      : Length of synthetic series (only used if data_path is None).
    seed             : Random seed.

    Returns
    -------
    Metrics dict with keys: mse, rmse, mae, se, r, p95
    """
    np.random.seed(seed)
    device = _device()

    print("=" * 62)
    print(f"  Model Evaluation  —  {label}")
    print(f"  Checkpoint : {model_path}")
    print(f"  Device     : {device}")
    print("=" * 62)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\n[1/4] Loading model weights …")
    model = load_model(model_path, num_hidden=lstm_hidden, dropout=lstm_dropout)
    model.eval()

    # ── Load data ─────────────────────────────────────────────────────────────
    already_log: bool
    if data_path is not None:
        print(f"\n[2/4] Loading data from '{data_path}' …")
        series = load_from_csv(
            data_path,
            target_col=target_col,
            time_col=time_col,
            filter_outliers=filter_outliers,
            use_preprocessing=use_preprocessing,
        )
        already_log = use_preprocessing
    else:
        print(f"\n[2/4] No data_path — using synthetic traffic (n={n_synthetic}) …")
        series      = generate_synthetic_traffic(n=n_synthetic, seed=seed)
        already_log = False
        print(f"      Min: {series.min():.1f}  Max: {series.max():.1f}")

    # ── FCM + WES + normalise ─────────────────────────────────────────────────
    print("\n[3/4] FCM + WES preprocessing …")
    predictors, _, Pn_norm = _build_pn_norm(
        series, n_clusters, wes_alpha, already_log, label=label
    )

    X, y_true = make_sequences(Pn_norm, lookback=lookback)
    print(f"      Sequences: {len(X)}  (lookback={lookback})")

    # ── Inference + metrics ───────────────────────────────────────────────────
    print("\n[4/4] Running inference …")
    y_pred  = predict(model, X, device=device)
    metrics = compute_metrics(y_true, y_pred, label=label)

    plot_evaluation(
        raw_series=series,
        Pn_norm=Pn_norm,
        y_true=y_true,
        y_pred=y_pred,
        metrics=metrics,
        save_dir=save_dir,
        target_col=target_col,
        label=label,
    )

    return metrics


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a saved TrafficLSTM checkpoint on new data"
    )
    parser.add_argument("--model",       type=str, required=True,
                        help="Path to saved .pt weights file")
    parser.add_argument("--data",        type=str, default=None,
                        help="CSV to evaluate on (omit for synthetic fallback)")
    parser.add_argument("--target",      type=str, default="Flow Bytes/s",
                        help="Column to predict (default: 'Flow Bytes/s')")
    parser.add_argument("--time-col",    type=str, default=None,
                        help="Timestamp column for chronological sorting")
    parser.add_argument("--no-preproc",  action="store_true",
                        help="Skip preprocessing.py (CSV already clean)")
    parser.add_argument("--iqr",         action="store_true",
                        help="Enable IQR outlier filtering")
    parser.add_argument("--clusters",    type=int,   default=5,
                        help="FCM cluster count — must match training (default: 5)")
    parser.add_argument("--alpha",       type=float, default=0.5,
                        help="WES alpha — must match training (default: 0.5)")
    parser.add_argument("--lookback",    type=int,   default=24,
                        help="Sequence lookback — must match training (default: 24)")
    parser.add_argument("--hidden",      type=int,   default=128,
                        help="LSTM hidden units — must match architecture (default: 128)")
    parser.add_argument("--dropout",     type=float, default=0.2,
                        help="LSTM dropout — must match architecture (default: 0.2)")
    parser.add_argument("--label",       type=str,   default="Evaluation",
                        help="Display label for plots and output")
    parser.add_argument("--save-dir",    type=str,   default="eval_outputs",
                        help="Directory for output plots (default: eval_outputs)")
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    evaluate_checkpoint(
        model_path       = args.model,
        data_path        = args.data,
        target_col       = args.target,
        time_col         = args.time_col,
        filter_outliers  = args.iqr,
        use_preprocessing= not args.no_preproc,
        n_clusters       = args.clusters,
        wes_alpha        = args.alpha,
        lookback         = args.lookback,
        lstm_hidden      = args.hidden,
        lstm_dropout     = args.dropout,
        label            = args.label,
        save_dir         = args.save_dir,
        seed             = args.seed,
    )
