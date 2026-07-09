"""
Intelligent Hybrid Model for Network Traffic Prediction
========================================================
Implements the FCM + WES + LSTM pipeline from:
  Aldhyani et al., "Intelligent Hybrid Model to Enhance Time Series
  Models for Predicting Network Traffic", IEEE Access 2020.

Backend: PyTorch (Python 3.12+)

Pipeline
--------
1. Load & preprocess real data via preprocessing.py  (or use synthetic fallback)
2. Sort by time, extract Flow Bytes/s as a 1-D temporal series
3. Fuzzy C-Means (FCM) clustering  -> 5 clusters
4. Weighted Exponential Smoothing (WES) per cluster  -> 5 predictors
5. Combine predictors -> Pn, normalise
6. LSTM model trained on sliding-window sequences
7. Evaluate MSE / RMSE / MAE / Pearson R  +  save plots

Transfer Learning
-----------------
Two-phase training for general -> IoT domain adaptation:

  Phase 1 - pretrain() on general internet traffic (full pipeline above)
  Phase 2 - finetune() on IoT data:
      • Re-runs FCM + WES on IoT data (IoT has different cluster structure)
      • Stage A: freeze LSTM layers, train only the regression head (fc1/fc2)
      • Stage B: unfreeze all layers, train at a low LR  (set full_epochs=0 to skip)

Usage
-----
# Single-domain training:
    from network_traffic_model import run_pipeline
    run_pipeline(data_path="flows.csv")

# Transfer learning (end-to-end):
    from network_traffic_model import pretrain_and_finetune
    pretrain_and_finetune(general_data_path="general.csv", iot_data_path="iot.csv")

# Transfer learning (separate phases):
    from network_traffic_model import pretrain, finetune
    pretrain("general.csv", save_path="ckpt/pretrained.pt")
    finetune("iot.csv",     model_path="ckpt/pretrained.pt")

# With synthetic data (no CSV needed):
    run_pipeline()

# CLI - single domain:
    python network_traffic_model.py --data flows.csv --save-dir my_outputs

# CLI - transfer learning:
    python network_traffic_model.py --mode transfer \\
        --general general.csv --iot iot.csv --save-dir outputs_tl

# CLI - fine-tune only (skip pre-train):
    python network_traffic_model.py --mode transfer \\
        --iot iot.csv --pretrained ckpt/pretrained.pt
"""

import os, sys, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, mean_absolute_error
import skfuzzy as fuzz

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _device() -> torch.device:
    """Return CUDA if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_from_csv(
    data_path: str,
    target_col: str = "Flow Bytes/s",
    time_col: str | None = None,
    filter_outliers: bool = False,
    use_preprocessing: bool = True,
) -> np.ndarray:
    """
    Load a network-flow CSV and return a 1-D float32 array of `target_col`
    values in temporal order, ready for FCM -> WES -> LSTM.

    Parameters
    ----------
    data_path        : Path to the CSV file.
    target_col       : Column to predict. preprocessing.py applies log1p to
                       "Flow Bytes/s" automatically, so values arrive
                       already log-transformed.
    time_col         : Optional timestamp column for explicit chronological
                       sorting. If None, original row order is kept.
    filter_outliers  : Passed to preprocess(). Defaults to False - IQR
                       filtering removes rows, which breaks temporal continuity
                       and discards genuine burst events. remove_negatives()
                       still runs and is safe to keep.
    use_preprocessing: Set False to load the CSV as-is (already clean).
    """
    if use_preprocessing:
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            from preprocessing import preprocess
        except ImportError as exc:
            raise ImportError(
                "preprocessing.py not found on sys.path. Place it next to "
                "network_traffic_model.py or pass use_preprocessing=False."
            ) from exc
        print(f"      Running preprocessing pipeline (filter_outliers={filter_outliers}) …")
        df = preprocess(data_path, filter_outliers=filter_outliers)
    else:
        print("      Loading CSV directly (no preprocessing) …")
        df = pd.read_csv(data_path)

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available: {df.columns.tolist()}"
        )

    if time_col and time_col in df.columns:
        df = df.sort_values(time_col).reset_index(drop=True)
        print(f"      Sorted by '{time_col}'.")
    else:
        print("      No time_col specified - using original row order.")

    series = np.clip(df[target_col].values.astype(np.float32), 0, None)
    print(f"      Series length: {len(series)}  |  "
          f"Min: {series.min():.4f}  Max: {series.max():.4f}")
    return series


def generate_synthetic_traffic(n: int = 1254, seed: int = 42) -> np.ndarray:
    """
    Bursty 4G-style traffic series (diurnal + weekly seasonality + Poisson
    bursts). Used as a fallback when no data_path is supplied.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    diurnal = 1500 + 1200 * np.sin(2 * np.pi * t / 24 - np.pi / 2)
    weekly  =  400 * np.sin(2 * np.pi * t / (24 * 7))
    bursts  = np.zeros(n)
    for bt, bm, bd in zip(
        rng.integers(0, n, 30),
        rng.uniform(500, 3000, 30),
        rng.integers(2, 10, 30),
    ):
        end = min(int(bt + bd), n)
        bursts[bt:end] += bm * np.exp(-np.linspace(0, 3, end - bt))
    traffic = np.clip(diurnal + weekly + bursts + rng.normal(0, 80, n), 50, None)
    return traffic.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  FCM Clustering  (Algorithm 2.2)
# ──────────────────────────────────────────────────────────────────────────────

def fcm_cluster(
    data: np.ndarray,
    n_clusters: int = 5,
    m: float = 2.0,
    error: float = 1e-6,
    maxiter: int = 1000,
):
    """
    Fuzzy C-Means. Returns (centres, U).
    U has shape (n_clusters, n_samples); skfuzzy expects (features, samples).
    """
    centres, U, _, _, _, _, _ = fuzz.cluster.cmeans(
        data.reshape(1, -1),
        c=n_clusters, m=m, error=error, maxiter=maxiter, init=None,
    )
    return centres.flatten(), U


def fcm_predict(
    data: np.ndarray,
    centres: np.ndarray,
    m: float = 2.0,
    error: float = 1e-6,
    maxiter: int = 1000,
):
    """
    Assign new data to ALREADY-FITTED cluster centres - no refit.
    Use this for every call after the one fit-mode call that
    established a checkpoint's calibration (see _build_pn_norm). Calling
    fcm_cluster again produces a different clustering each time (`init=None` is a random init),
    which silently decorrelates a frozen LSTM's context from what its weights
    were actually calibrated against.
    """
    U, _, _, _, _, _ = fuzz.cluster.cmeans_predict(
        data.reshape(1, -1), cntr_trained=centres.reshape(-1, 1),
        m=m, error=error, maxiter=maxiter,
    )
    return U


def assign_clusters(U: np.ndarray) -> np.ndarray:
    """Hard assignment - each sample -> cluster with highest membership."""
    return np.argmax(U, axis=0)


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Weighted Exponential Smoothing  (Algorithm 3.3)
# ──────────────────────────────────────────────────────────────────────────────

def weighted_exponential_smoothing(series: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """P_{t} = α·y_t + (1-α)·P_{t-1}  applied element-wise."""
    out = np.empty_like(series, dtype=np.float32)
    out[0] = series[0]
    for i in range(1, len(series)):
        out[i] = alpha * series[i] + (1.0 - alpha) * out[i - 1]
    return out


def build_cluster_predictors(
    data: np.ndarray,
    U: np.ndarray,
    n_clusters: int = 5,
    alpha: float = 0.5,
):
    """
    For each cluster k:  cluster_series_k = U[k] * data  ->  WES  ->  P_k
    Combined predictor:  Pn = P1 + P2 + … + Pk

    Returns (predictors of shape (n_clusters, n), Pn of shape (n,))
    """
    predictors = []
    for k in range(n_clusters):
        P_k = weighted_exponential_smoothing(
            (U[k] * data).astype(np.float32), alpha=alpha
        )
        predictors.append(P_k)
    Pn = np.sum(np.stack(predictors, axis=0), axis=0)
    return np.array(predictors), Pn


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Normalisation  (Eq. 5 - scale to [0, 2])
# ──────────────────────────────────────────────────────────────────────────────

def log_normalise(Pn: np.ndarray) -> np.ndarray:
    """log1p then min-max scale to [0, 2]. Use for raw (non-log) data."""
    log_pn = np.log1p(Pn)
    mn, mx = log_pn.min(), log_pn.max()
    return 2.0 * (log_pn - mn) / (mx - mn + 1e-8)


def minmax_normalise(Pn: np.ndarray) -> np.ndarray:
    """Plain min-max to [0, 2]. Use when data is already log-transformed."""
    mn, mx = Pn.min(), Pn.max()
    return 2.0 * (Pn - mn) / (mx - mn + 1e-8)


# ──────────────────────────────────────────────────────────────────────────────
# 4b.  Delta-target transform  (Δy = y[t] - y[t-1])
# ──────────────────────────────────────────────────────────────────────────────

def to_delta(series: np.ndarray) -> tuple[np.ndarray, float]:
    """
    First-difference the series so the model learns increments instead of
    levels.  The initial value is stored so reconstruction is exact.

    Parameters
    ----------
    series : 1-D float32 normalised series of length N.

    Returns
    -------
    delta  : float32 array of length N-1  (Δy[t] = y[t] - y[t-1])
    y0     : float  - series[0], needed to invert the transform.
    """
    delta = np.diff(series.astype(np.float32))
    return delta, float(series[0])


def from_delta(delta_pred: np.ndarray, y0: float) -> np.ndarray:
    """
    Reconstruct level predictions from predicted increments via cumulative sum.

    Parameters
    ----------
    delta_pred : Predicted Δy values, shape (N,) or (N, horizon).
    y0         : The last *known* level before the first predicted increment.
                 For training sequences this is series[lookback-1]; for the
                 test set it is the last training observation.

    Returns
    -------
    levels : float32 array of the same shape as delta_pred.
    """
    if delta_pred.ndim == 1:
        return np.concatenate([[y0], y0 + np.cumsum(delta_pred)])[1:].astype(np.float32)
    # multi-step: each row is an independent horizon; reconstruct row-wise
    # y0 for row i is the level at the anchor point of that window
    # (caller must pass a 1-D array of per-row anchors in this case)
    raise ValueError(
        "Pass a 1-D array of anchor values for multi-step delta reconstruction; "
        "use from_delta_ms() instead."
    )


def from_delta_ms(delta_pred: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """
    Reconstruct multi-step level predictions from predicted increments.

    Parameters
    ----------
    delta_pred : (N, horizon)  - predicted increments for each window.
    anchors    : (N,)          - y[t-1] (the last input value) for each window,
                                 used as the starting level for cumsum.

    Returns
    -------
    levels : (N, horizon) float32 array of reconstructed level predictions.
    """
    # cumsum along the horizon axis, then add each window's anchor
    cum = np.cumsum(delta_pred, axis=1)          # (N, horizon)
    return (cum + anchors[:, np.newaxis]).astype(np.float32)




def make_sequences(series: np.ndarray, lookback: int = 24, horizon: int = 1):
    """
    Sliding-window sequences for LSTM.

    Parameters
    ----------
    series   : 1-D float32 array.
    lookback : Number of past time steps fed as input.
    horizon  : Number of future steps to predict.
               horizon=1  -> y shape (N,)          [single-step, backward-compatible]
               horizon>1  -> y shape (N, horizon)  [multi-step direct]

    Returns
    -------
    X : (N, lookback, 1)
    y : (N,) if horizon==1, else (N, horizon)
    """
    X, y = [], []
    for i in range(lookback, len(series) - horizon + 1):
        X.append(series[i - lookback:i])
        target = series[i:i + horizon]
        y.append(target[0] if horizon == 1 else target)
    X = np.array(X, dtype=np.float32)[:, :, np.newaxis]  # (N, lookback, 1)
    y = np.array(y, dtype=np.float32)                     # (N,) or (N, horizon)
    return X, y


# ──────────────────────────────────────────────────────────────────────────
# TIME-BASED TARGET: "aggregate of the next `horizon_seconds` of real time"
# ──────────────────────────────────────────────────────────────────────────
# Input side is still flow-indexed, still `lookback` flows -
# the label changes, from "the very next flow's value" to "what
# happens across the next minute of wall-clock time".

def build_next_interval_targets(
    timestamps,
    values: np.ndarray,
    horizon_seconds: float = 300.0,
    agg: str = "mean",
):
    """
    For every flow i, aggregate `values` over all flows whose timestamp
    falls in (timestamps[i], timestamps[i] + horizon_seconds] - i.e. "the
    next `horizon_seconds` of real time after flow i".

    Parameters
    ----------
    timestamps : 1-D, parseable by pd.to_datetime, SORTED ascending and
                 index-aligned with `values` (preprocessing.clean_data now
                 sorts by Timestamp for exactly this reason).
    values     : 1-D float array, same length as `timestamps` - whatever
                 metric you want aggregated (e.g. log1p'd Flow Bytes/s).
    horizon_seconds : Width of the forecast window (60 = "next minute").
    agg        : "mean" (average rate over the interval), "sum" (total),
                 or "count" (how many flows arrive - a throughput proxy;
                 useful on its own, or train two heads for both).

    Returns
    -------
    targets    : (N,) float32. Idle intervals (0 flows observed in the
                 horizon) correctly return 0.0 for mean/sum/count - "no traffic coming"
    valid_mask : (N,) bool. False wherever timestamps[i] + horizon_seconds
                 falls after the last observed timestamp - we don't
                 actually know what happened there (the capture ended),
                 so a 0 there would mean "unobserved", not "idle". Drop
                 these before training; do NOT trust them as targets.
    """
    ts = pd.to_datetime(pd.Series(timestamps)).values.astype("datetime64[ns]")
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if len(ts) != n:
        raise ValueError(f"timestamps ({len(ts)}) and values ({n}) length mismatch.")

    cumsum = np.concatenate([[0.0], np.cumsum(values)])
    horizon = np.timedelta64(int(round(horizon_seconds * 1e9)), "ns")
    end_ts = ts + horizon

    # hi[i] = first index with ts[idx] > end_ts[i]  (exclusive upper bound)
    hi = np.searchsorted(ts, end_ts, side="right")
    lo = np.arange(1, n + 1)                          # flows strictly after i
    count = np.clip(hi - lo, 0, None)

    if agg == "count":
        targets = count.astype(np.float64)
    elif agg in ("sum", "mean"):
        sums = cumsum[hi] - cumsum[lo]
        targets = sums if agg == "sum" else np.divide(
            sums, count, out=np.zeros(n), where=count > 0
        )
    else:
        raise ValueError(f"agg must be 'mean', 'sum', or 'count' (got {agg!r})")

    valid_mask = end_ts <= ts[-1]
    return targets.astype(np.float32), valid_mask


def make_interval_sequences(
    series: np.ndarray,
    targets: np.ndarray,
    valid_mask: np.ndarray,
    lookback: int = 48,
):
    """
    X[k] = series[k : k+lookback]          - the last `lookback` flows (e.g. Pn_norm).
    y[k] = targets[k+lookback-1]           - the next_interval_targets
                                              value for the LAST flow in
                                              that window, i.e. "aggregate
                                              of the next horizon_seconds
                                              starting right after this
                                              window ends".

    Windows whose target isn't valid_mask (the forecast horizon runs past
    the end of observed data) are dropped, not zero-filled.
    """
    n = len(series)
    if len(targets) != n or len(valid_mask) != n:
        raise ValueError("series, targets, and valid_mask must be the same length.")

    X, y = [], []
    for k in range(n - lookback + 1):
        idx = k + lookback - 1
        if not valid_mask[idx]:
            continue
        X.append(series[k:k + lookback])
        y.append(targets[idx])

    X = np.array(X, dtype=np.float32)[:, :, np.newaxis]  # (N, lookback, 1)
    y = np.array(y, dtype=np.float32)                     # (N,)
    return X, y

# ──────────────────────────────────────────────────────────────────────────────
# 6.  PyTorch LSTM model
# ──────────────────────────────────────────────────────────────────────────────

class TrafficLSTM(nn.Module):
    """
    Stacked two-layer LSTM for univariate time-series regression.

    Architecture mirrors Table 4 of the paper (adapted for CPU training):
      Layer 1 : LSTM(input=1, hidden=num_hidden)  + Dropout
      Layer 2 : LSTM(input=num_hidden, hidden=num_hidden//2)  + Dropout
      Head    : Linear(num_hidden//2 -> 32) -> ReLU -> Linear(32 -> horizon)

    Parameters
    ----------
    num_hidden : Hidden units in the first LSTM layer.
    dropout    : Dropout rate applied after each LSTM layer.
    horizon    : Number of future steps predicted simultaneously.
                 horizon=1  -> output shape (batch,)   [single-step]
                 horizon>1  -> output shape (batch, horizon)  [multi-step direct]
    """

    def __init__(self, num_hidden: int = 128, dropout: float = 0.2, horizon: int = 1):
        super().__init__()
        self.horizon = horizon
        self.lstm1   = nn.LSTM(input_size=1, hidden_size=num_hidden,
                               batch_first=True)
        self.drop1   = nn.Dropout(dropout)
        self.lstm2   = nn.LSTM(input_size=num_hidden,
                               hidden_size=num_hidden // 2,
                               batch_first=True)
        self.drop2   = nn.Dropout(dropout)
        self.attention = nn.Linear(num_hidden // 2, 1)
        self.fc1     = nn.Linear(num_hidden // 2, 32)
        self.relu    = nn.ReLU()
        self.fc2     = nn.Linear(32, horizon)

    def forward(self, x: torch.Tensor, return_context: bool = False):
        # x: (batch, lookback, 1)
        out, _ = self.lstm1(x)           # (batch, lookback, num_hidden)
        out    = self.drop1(out)

        out, _ = self.lstm2(out)         # (batch, lookback, num_hidden//2)
        out    = self.drop2(out)

        # Attention
        weights = torch.softmax(self.attention(out), dim=1)
        context = torch.sum(weights * out, dim=1)   # (batch, num_hidden//2)

        head_in = self.relu(self.fc1(context))
        pred    = self.fc2(head_in)      # (batch, horizon)
        # Squeeze trailing dim only for single-step to stay backward-compatible
        pred = pred.squeeze(-1) if self.horizon == 1 else pred

        if return_context:
            # Raw attention-pooled context (num_hidden//2), *before* fc1/relu.
            # This is what fusion.py hands to the GNN - richer than the
            # post-fc1 head_in, and not squashed by the final prediction head.
            return pred, context
        return pred


def build_lstm(num_hidden: int = 128, dropout: float = 0.2, horizon: int = 1) -> TrafficLSTM:
    return TrafficLSTM(num_hidden=num_hidden, dropout=dropout, horizon=horizon)


# ──────────────────────────────────────────────────────────────────────────────
# 7.  Training loop
# ──────────────────────────────────────────────────────────────────────────────

def train_model(
    model: TrafficLSTM,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 60,
    batch_size: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    val_split: float = 0.1,
    patience: int = 8,
    device: torch.device | None = None,
    trainable_only: bool = False,
) -> dict:
    """
    Train the LSTM with Adam + MSE loss + early stopping on validation loss.

    Parameters
    ----------
    trainable_only : If True, the optimizer only covers parameters where
                     requires_grad=True (used during head-only fine-tuning so
                     that L2 weight decay is not applied to frozen LSTM weights).

    Returns a history dict with keys 'train_loss' and 'val_loss'.
    """
    if device is None:
        device = _device()
    model = model.to(device)

    # Validation split (no shuffling - preserve temporal order)
    n_val   = max(1, int(len(X_train) * val_split))
    n_tr    = len(X_train) - n_val
    X_tr, X_val = X_train[:n_tr], X_train[n_tr:]
    y_tr, y_val = y_train[:n_tr], y_train[n_tr:]

    def to_loader(X, y, shuffle=False):
        # Keep tensors on CPU - batches are moved to device inside the loop.
        # Moving the full dataset to GPU upfront causes OOM on large inputs.
        ds = TensorDataset(
            torch.from_numpy(X),  # CPU
            torch.from_numpy(y),  # CPU
        )
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            pin_memory=(device.type == "cuda"),  # speeds up CPU->GPU transfers
        )

    train_loader = to_loader(X_tr,  y_tr,  shuffle=False)
    val_loader   = to_loader(X_val, y_val, shuffle=False)

    params = (
        [p for p in model.parameters() if p.requires_grad]
        if trainable_only
        else model.parameters()
    )
    optimiser = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    criterion  = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=3, min_lr=1e-6)
    history    = {"train_loss": [], "val_loss": []}
    best_val   = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        # ── train ─────────────────────────────────────────────────────────
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            tr_losses.append(loss.item())
        tr_loss = float(np.mean(tr_losses))

        # ── validate ───────────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                val_losses.append(criterion(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)

        current_lr = optimiser.param_groups[0]["lr"]
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)

        # ── early stopping ─────────────────────────────────────────────────
        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"      Early stopping at epoch {epoch}  "
                      f"(best val loss: {best_val:.6f})")
                break

        if epoch % 10 == 0 or epoch == 1:
            print(f"      Epoch {epoch:3d}/{epochs}  "
                f"train={tr_loss:.6f}  "
                f"val={val_loss:.6f}  "
                f"lr={current_lr:.2e}"
            )

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    return history


# ──────────────────────────────────────────────────────────────────────────────
# 8.  Inference
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model, X, batch_size=1024, device=None):
    if device is None:
        device = _device()
    model.to(device)
    model.eval()

    preds = []

    for i in range(0, len(X), batch_size):
        batch = torch.tensor(
            X[i:i+batch_size],
            dtype=torch.float32,
            device=device
        )

        pred = model(batch)
        preds.append(pred.cpu())

    return torch.cat(preds).numpy()

# ──────────────────────────────────────────────────────────────────────────────
# 9.  Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    mse  = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae  = mean_absolute_error(y_true, y_pred)
    r, _ = pearsonr(y_true.astype(float), y_pred.astype(float))
    se   = float(np.std(y_true - y_pred))
    print(f"\n{'─'*52}")
    print(f"  {label}")
    print(f"{'─'*52}")
    print(f"  MSE  : {mse:.6f}")
    print(f"  RMSE : {rmse:.6f}")
    print(f"  MAE  : {mae:.6f}")
    print(f"  SE   : {se:.6f}")
    print(f"  R    : {r * 100:.2f}%")
    return dict(mse=mse, rmse=rmse, mae=mae, se=se, r=r)


# ──────────────────────────────────────────────────────────────────────────────
# 10.  Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_results(
    raw_series: np.ndarray,
    Pn_norm: np.ndarray,
    train_true: np.ndarray,
    train_pred: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
    metrics_train: dict,
    metrics_test: dict,
    predictors: np.ndarray,
    history: dict,
    save_dir: str,
    target_col: str = "Flow Bytes/s",
) -> None:
    os.makedirs(save_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-darkgrid")

    # 1 - Raw series + Pn
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    axes[0].plot(raw_series, color="#2196F3", lw=0.8, alpha=0.85, label=target_col)
    axes[0].set_title(f"Input Series: {target_col}", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Value")
    axes[0].legend()
    axes[1].plot(Pn_norm, color="#E91E63", lw=0.9,
                 label="FCM-WES Combined Predictor Pn (normalised)")
    axes[1].set_title("FCM + WES Preprocessing Output", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Sample index"); axes[1].set_ylabel("Normalised [0-2]")
    axes[1].legend()
    plt.tight_layout()
    fig.savefig(f"{save_dir}/01_series_and_pn.png", dpi=150)
    plt.close()

    # 2 - Five cluster predictors
    n_clusters = len(predictors)
    fig, axes = plt.subplots(n_clusters, 1, figsize=(14, 3 * n_clusters))
    colors = ["#3F51B5", "#009688", "#FF5722", "#9C27B0", "#FFC107"]
    for k, (ax, col) in enumerate(zip(axes, colors)):
        ax.plot(predictors[k], color=col, lw=0.8)
        ax.set_title(f"Cluster P{k+1}", fontsize=10)
        ax.set_ylabel("Weighted value")
    axes[-1].set_xlabel("Sample index")
    plt.suptitle("Five WES Predictors from FCM Clusters",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(f"{save_dir}/02_five_predictors.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3 - Training performance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(train_true, label="Observed",  color="#2196F3", lw=0.9)
    axes[0].plot(train_pred, label="Predicted", color="#FF5722", lw=0.9, alpha=0.8)
    axes[0].set_title(f"Training  |  R={metrics_train['r']*100:.2f}%",
                      fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Normalised value")
    axes[0].legend()
    axes[1].plot(train_true - train_pred, color="#9C27B0", lw=0.7, alpha=0.8)
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_title(
        f"Training Errors  |  MSE={metrics_train['mse']:.4f}  "
        f"RMSE={metrics_train['rmse']:.4f}", fontsize=11)
    axes[1].set_xlabel("Sample index"); axes[1].set_ylabel("Error")
    plt.tight_layout()
    fig.savefig(f"{save_dir}/03_training_performance.png", dpi=150)
    plt.close()

    # 4 - Testing performance
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(test_true, label="Observed",  color="#2196F3", lw=0.9)
    axes[0].plot(test_pred, label="Predicted", color="#4CAF50", lw=0.9, alpha=0.8)
    axes[0].set_title(f"Testing (Forecast)  |  R={metrics_test['r']*100:.2f}%",
                      fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Sample index"); axes[0].set_ylabel("Normalised value")
    axes[0].legend()
    axes[1].plot(test_true - test_pred, color="#FF9800", lw=0.7, alpha=0.8)
    axes[1].axhline(0, color="black", lw=0.8, ls="--")
    axes[1].set_title(
        f"Testing Errors  |  MSE={metrics_test['mse']:.4f}  "
        f"RMSE={metrics_test['rmse']:.4f}", fontsize=11)
    axes[1].set_xlabel("Sample index"); axes[1].set_ylabel("Error")
    plt.tight_layout()
    fig.savefig(f"{save_dir}/04_testing_performance.png", dpi=150)
    plt.close()

    # 5 - Regression plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, true, pred, title, color in [
        (axes[0], train_true, train_pred,
         f"Train  R={metrics_train['r']*100:.2f}%", "#3F51B5"),
        (axes[1], test_true,  test_pred,
         f"Test   R={metrics_test['r']*100:.2f}%",  "#009688"),
    ]:
        ax.scatter(true, pred, s=6, alpha=0.4, color=color, label="Data")
        lims = [min(true.min(), pred.min()), max(true.max(), pred.max())]
        ax.plot(lims, lims, "k--", lw=1.2, label="Y=T")
        p = np.poly1d(np.polyfit(true, pred, 1))
        xs = np.linspace(lims[0], lims[1], 200)
        ax.plot(xs, p(xs), color="red", lw=1.5, label="Fit")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Target"); ax.set_ylabel("Output")
        ax.legend(fontsize=8)
    plt.suptitle("Regression Plot - Proposed LSTM Model",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(f"{save_dir}/05_regression_plot.png", dpi=150)
    plt.close()

    # 6 - Metrics bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    names = ["MSE", "RMSE", "MAE", "SE"]
    x, w  = np.arange(len(names)), 0.35
    b1 = ax.bar(x - w/2, [metrics_train[k.lower()] for k in names],
                w, label="Train", color="#3F51B5", alpha=0.85)
    b2 = ax.bar(x + w/2, [metrics_test[k.lower()]  for k in names],
                w, label="Test",  color="#FF5722", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=12)
    ax.set_ylabel("Error value", fontsize=11)
    ax.set_title("Model Error Metrics - Train vs Test",
                 fontsize=13, fontweight="bold")
    ax.legend()
    for bar in list(b1) + list(b2):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.0005,
                f"{bar.get_height():.4f}",
                ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    fig.savefig(f"{save_dir}/06_metrics_summary.png", dpi=150)
    plt.close()

    # 7 - Training loss curve
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(history["train_loss"], label="Train loss",      color="#3F51B5")
    ax.plot(history["val_loss"],   label="Validation loss", color="#FF5722")
    ax.set_title("LSTM Training Loss", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
    ax.legend(); plt.tight_layout()
    fig.savefig(f"{save_dir}/07_training_loss.png", dpi=150)
    plt.close()

    print(f"\nAll plots saved to  {save_dir}/")


# ──────────────────────────────────────────────────────────────────────────────
# 11.  Main pipeline
# ──────────────────────────────────────────────────────────────────────────────

def run_pipeline(
    # ── Data ──────────────────────────────────────────────────────────────────
    data_path: str | None = None,       # CSV path; None -> synthetic fallback
    target_col: str = "Flow Bytes/s",   # Column to predict
    time_col: str | None = None,        # Timestamp column for sorting
    filter_outliers: bool = False,      # False = skip IQR filter (recommended)
    use_preprocessing: bool = True,     # Run preprocessing.py first
    already_log: bool = True,           # True when preprocessing applied log1p
    # ── Model hyper-parameters ────────────────────────────────────────────────
    n_clusters: int = 5,
    wes_alpha: float = 0.5,
    lookback: int = 24,
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    epochs: int = 60,
    batch_size: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    train_ratio: float = 0.8,
    patience: int = 8,
    # ── Misc ──────────────────────────────────────────────────────────────────
    seed: int = 42,
    save_dir: str = "outputs",
    n_synthetic: int = 1254,
):
    """
    End-to-end FCM + WES + LSTM training pipeline (PyTorch backend).

    Parameters
    ----------
    data_path        : Path to CSV preprocessed by preprocessing.py.
    target_col       : Column name of the univariate series to predict.
    time_col         : Timestamp column for chronological row sorting.
    filter_outliers  : Enable IQR outlier removal (not recommended for time
                       series - drops rows and breaks temporal continuity).
    use_preprocessing: Set False to skip preprocessing.py (CSV already clean).
    already_log      : True (default) when preprocessing.py was used, because
                       it applies log1p to Flow Bytes/s. Skips the redundant
                       second log and uses plain min-max scaling instead.
    n_clusters       : Number of FCM clusters (paper: 5).
    wes_alpha        : Exponential smoothing factor α ∈ (0,1] (paper: 0.5).
    lookback         : LSTM sliding-window length in time steps (default: 24).
    lstm_hidden      : Hidden units in the first LSTM layer (paper: 250).
    lstm_dropout     : Dropout rate between LSTM layers.
    epochs           : Maximum training epochs.
    batch_size       : Mini-batch size (paper: 120).
    lr               : Adam learning rate.
    train_ratio      : Fraction of sequences used for training (paper: 0.8).
    patience         : Early-stopping patience in epochs.
    seed             : Random seed for reproducibility.
    save_dir         : Directory for output plots.
    n_synthetic      : Length of fallback synthetic series.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()

    print("=" * 62)
    print("  Hybrid FCM + WES + LSTM  -  Network Traffic Prediction")
    print(f"  Device: {device}")
    print("=" * 62)

    # ── Step 1: Load data ─────────────────────────────────────────────────────
    if data_path is not None:
        print(f"\n[1/6] Loading real data from '{data_path}' …")
        series = load_from_csv(
            data_path,
            target_col=target_col,
            time_col=time_col,
            filter_outliers=filter_outliers,
            use_preprocessing=use_preprocessing,
        )
    else:
        print(f"\n[1/6] No data_path - generating synthetic traffic (n={n_synthetic}) …")
        series     = generate_synthetic_traffic(n=n_synthetic, seed=seed)
        already_log = False
        print(f"      Min: {series.min():.1f}  Max: {series.max():.1f}")

    # ── Step 2: FCM clustering ────────────────────────────────────────────────
    print(f"\n[2/6] Fuzzy C-Means clustering  (c={n_clusters}) …")
    centres, U = fcm_cluster(series, n_clusters=n_clusters)
    labels = assign_clusters(U)
    print(f"      Cluster centres: {np.sort(centres).round(4)}")
    for k in range(n_clusters):
        print(f"      Cluster {k+1}: {(labels == k).sum()} samples")

    # ── Step 3: WES per cluster -> Pn ─────────────────────────────────────────
    print(f"\n[3/6] Weighted Exponential Smoothing  (α={wes_alpha}) …")
    predictors, Pn = build_cluster_predictors(series, U, n_clusters, wes_alpha)
    print(f"      Pn  ->  Min: {Pn.min():.4f}  Max: {Pn.max():.4f}")

    # ── Step 4: Normalise ─────────────────────────────────────────────────────
    print("\n[4/6] Normalising Pn …")
    Pn_norm = minmax_normalise(Pn) if already_log else log_normalise(Pn)
    strategy = "min-max only (log already applied)" if already_log else "log1p + min-max"
    print(f"      Strategy : {strategy}")
    print(f"      Range    : [{Pn_norm.min():.4f}, {Pn_norm.max():.4f}]")

    # ── Step 5: Sequences + split ─────────────────────────────────────────────
    print(f"\n[5/6] Building sequences  (lookback={lookback}) …")
    X, y = make_sequences(Pn_norm, lookback=lookback)
    split   = int(len(X) * train_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"      Total: {len(X)}  ->  Train: {len(X_train)}  |  Test: {len(X_test)}")

    # ── Step 6: Train + evaluate ──────────────────────────────────────────────
    print(f"\n[6/6] Training LSTM  "
          f"(hidden={lstm_hidden}, dropout={lstm_dropout}, "
          f"lr={lr}, epochs={epochs}, batch={batch_size}) …")
    model   = build_lstm(num_hidden=lstm_hidden, dropout=lstm_dropout)
    history = train_model(
        model, X_train, y_train,
        epochs=epochs, batch_size=batch_size,
        lr=lr, weight_decay=weight_decay, patience=patience, device=device,
    )

    train_pred = predict(model, X_train, device=device)
    test_pred  = predict(model, X_test,  device=device)

    metrics_train = evaluate(y_train, train_pred, "Training Results")
    metrics_test  = evaluate(y_test,  test_pred,  "Testing Results  (Future Forecast)")

    plot_results(
        raw_series=series,
        Pn_norm=Pn_norm,
        train_true=y_train,
        train_pred=train_pred,
        test_true=y_test,
        test_pred=test_pred,
        metrics_train=metrics_train,
        metrics_test=metrics_test,
        predictors=predictors,
        history=history,
        save_dir=save_dir,
        target_col=target_col,
    )

    return model, metrics_train, metrics_test


# ──────────────────────────────────────────────────────────────────────────────
# 12.  Checkpoint helpers
# ──────────────────────────────────────────────────────────────────────────────

_PN_STAT_KEYS = ("n_clusters", "wes_alpha", "centres", "pn_min", "pn_max", "lookback")


def save_model(
    model: TrafficLSTM,
    path: str,
    n_clusters: int = None,
    wes_alpha: float = None,
    centres: np.ndarray = None,
    pn_min: float = None,
    pn_max: float = None,
    lookback: int = None,
) -> None:
    """
    Save model weights to disk. If the Pn-pipeline calibration stats are
    given (n_clusters, wes_alpha, centres, pn_min, pn_max - everything
    _build_pn_norm needs to run in apply mode, i.e. without refitting),
    they're saved alongside the weights so every later use of this
    checkpoint (evaluation, fusion, production) can reuse the EXACT
    clustering/normalisation this model was calibrated against instead of
    refitting a new, uncalibrated one. See _build_pn_norm's docstring.

    Backward compatible: if no stats are given, saves just the raw
    state_dict as before (old format) - load_model() below still reads
    both formats.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    stats = {"n_clusters": n_clusters, "wes_alpha": wes_alpha, "centres": centres,
              "pn_min": pn_min, "pn_max": pn_max, "lookback": lookback}
    if any(v is not None for v in stats.values()):
        missing = [k for k, v in stats.items() if v is None]
        if missing:
            print(f"WARNING: saving partial Pn-pipeline stats - missing {missing}. "
                  f"Downstream apply-mode calls needing these will fail; pass all "
                  f"of {_PN_STAT_KEYS} together or none at all.")
        torch.save({"state_dict": model.state_dict(), **stats}, path)
        print(f"Model + Pn-pipeline calibration saved -> {path}")
    else:
        torch.save(model.state_dict(), path)
        print(f"Model saved -> {path}  (NOTE: no Pn-pipeline stats attached - "
              f"anything loading this checkpoint will have to refit FCM/normalisation, "
              f"which will NOT match this model's actual calibration. Prefer calling "
              f"save_model with the stats _build_pn_norm returned.)")


def load_model(
    path: str,
    num_hidden: int = 128,
    dropout: float = 0.2,
) -> TrafficLSTM:
    """Load model weights from disk into a new TrafficLSTM instance. Reads
    both the old (raw state_dict) and new (dict with "state_dict" + stats)
    checkpoint formats - ignores the stats here; use load_pn_stats() to get
    those."""
    model = TrafficLSTM(num_hidden=num_hidden, dropout=dropout)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    print(f"Weights loaded ← {path}")
    return model


def load_pn_stats(path: str) -> dict | None:
    """
    Load the Pn-pipeline calibration stats (n_clusters, wes_alpha, centres,
    pn_min, pn_max, lookback) saved alongside a checkpoint by save_model().

    Returns None if `path` is an old-format checkpoint (a raw state_dict,
    saved before this fix, or saved without stats) - callers MUST treat
    that as "this checkpoint's calibration is unknown/unrecoverable", not
    silently refit a substitute. The centres a checkpoint was actually
    calibrated against were only ever held in memory during that training
    run and are gone once training ends unless persisted at the time.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and "state_dict" in ckpt):
        return None
    if any(ckpt.get(k) is None for k in _PN_STAT_KEYS):
        return None
    return {k: ckpt[k] for k in _PN_STAT_KEYS}


# ──────────────────────────────────────────────────────────────────────────────
# 13.  Transfer learning - shared helper
# ──────────────────────────────────────────────────────────────────────────────

def _build_pn_norm(
    series: np.ndarray,
    n_clusters: int,
    wes_alpha: float,
    already_log: bool,
    label: str = "",
    centres: np.ndarray | None = None,
    pn_min: float | None = None,
    pn_max: float | None = None,
) -> dict:
    """
    Run FCM -> WES -> normalise on `series`.

    Fit mode (centres=None, pn_min=None, pn_max=None) - use exactly ONCE
    per checkpoint lifecycle: inside finetune(), which establishes the
    calibration a checkpoint is delivered with (see finetune()'s own
    docstring on why IoT needs its own clustering, not pretrain()'s).
    Refits FCM from scratch (random init) and computes fresh min/max
    bounds.

    Apply mode (centres/pn_min/pn_max provided) - use for EVERY subsequent
    use of that checkpoint: evaluation, fusion, production inference.
    Reuses the exact clustering and normalisation bounds the LSTM was
    calibrated against instead of inventing new ones. Calling fit mode
    more than once for the same checkpoint silently decorrelates the
    LSTM's context output from what its weights actually expect - cluster
    boundaries and normalisation bounds it has never seen shift what any
    given Pn_norm value means, even though the output range is always
    forced to [0, 2] regardless of whether the input was in-distribution.

    Returns
    -------
    dict with keys: predictors, Pn, Pn_norm, centres, pn_min, pn_max
    (centres/pn_min/pn_max are whatever was used - freshly fit or passed
    in - so callers can persist them after a fit-mode call).
    """
    tag = f"[{label}] " if label else ""
    fitting = centres is None

    if fitting:
        print(f"\n{tag}Fuzzy C-Means (c={n_clusters}) - FITTING new centres …")
        centres, U = fcm_cluster(series, n_clusters=n_clusters)
    else:
        print(f"\n{tag}Fuzzy C-Means (c={n_clusters}) - applying persisted centres …")
        U = fcm_predict(series, centres)
    labels = assign_clusters(U)
    print(f"  Cluster centres: {np.sort(centres).round(4)}")
    for k in range(n_clusters):
        print(f"  Cluster {k+1}: {(labels == k).sum()} samples")

    print(f"{tag}Weighted Exponential Smoothing (α={wes_alpha}) …")
    predictors, Pn = build_cluster_predictors(series, U, n_clusters, wes_alpha)

    log_pn = Pn if already_log else np.log1p(Pn)
    if pn_min is None or pn_max is None:
        pn_min, pn_max = float(log_pn.min()), float(log_pn.max())
        print(f"  Normalisation bounds - FITTING fresh: [{pn_min:.4f}, {pn_max:.4f}]")
    else:
        print(f"  Normalisation bounds - applying persisted: [{pn_min:.4f}, {pn_max:.4f}]")
    Pn_norm = 2.0 * (log_pn - pn_min) / (pn_max - pn_min + 1e-8)
    print(f"  Output range: [{Pn_norm.min():.4f}, {Pn_norm.max():.4f}] "
          f"(forced to ~[0,2] by construction - NOT evidence the input was in-distribution)")

    return {
        "predictors": predictors, "Pn": Pn, "Pn_norm": Pn_norm,
        "centres": centres, "pn_min": pn_min, "pn_max": pn_max,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 14.  Transfer learning - head-only fine-tune training loop
# ──────────────────────────────────────────────────────────────────────────────

def _train_head_only(
    model: TrafficLSTM,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.0,
    patience: int = 8,
    device: torch.device = None,
) -> dict:
    """
    Freeze LSTM layers; train only fc1 and fc2 (regression head).

    Freezing the LSTMs preserves the temporal dynamics learned from general
    traffic while adapting the output mapping to the IoT value distribution.
    All gradients are re-enabled before returning for any subsequent full pass.
    """
    for param in model.parameters():
        param.requires_grad = False
    for layer in [model.fc1, model.fc2]:
        for param in layer.parameters():
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Head-only: {trainable:,} / {total:,} parameters trainable")

    history = train_model(
        model, X_train, y_train,
        epochs=epochs, batch_size=batch_size,
        lr=lr, weight_decay=weight_decay,
        patience=patience, device=device,
        trainable_only=True,  # only optimise unfrozen params
    )

    # Re-enable all gradients for any subsequent full fine-tune pass
    for param in model.parameters():
        param.requires_grad = True

    return history


# ──────────────────────────────────────────────────────────────────────────────
# 15.  Phase 1 - Pre-train on general internet traffic
# ──────────────────────────────────────────────────────────────────────────────

def pretrain(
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
    epochs: int = 60,
    batch_size: int = 120,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    train_ratio: float = 0.8,
    patience: int = 8,
    seed: int = 42,
    save_path: str | None = None,
    save_dir: str = "outputs/pretrain",
    n_synthetic: int = 1254,
) -> TrafficLSTM:
    """
    Full pre-training on general internet traffic.

    Runs the complete FCM -> WES -> LSTM pipeline with all layers trainable.
    Saves weights to `save_path` if provided so Phase 2 can load them.

    Parameters
    ----------
    data_path  : Path to general-traffic CSV.  None -> synthetic fallback.
    save_path  : Where to write pretrained weights (.pt).
    (all others mirror run_pipeline)

    Returns
    -------
    Trained TrafficLSTM ready for fine-tuning.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()

    print("=" * 62)
    print("  PHASE 1 - Pre-train on General Internet Traffic")
    print(f"  Device: {device}")
    print("=" * 62)

    already_log: bool
    if data_path is not None:
        print(f"\n[1/5] Loading general traffic from '{data_path}' …")
        series = load_from_csv(
            data_path,
            target_col=target_col,
            time_col=time_col,
            filter_outliers=filter_outliers,
            use_preprocessing=use_preprocessing,
        )
        already_log = use_preprocessing
    else:
        print(f"\n[1/5] No data_path - using synthetic traffic (n={n_synthetic}) …")
        series      = generate_synthetic_traffic(n=n_synthetic, seed=seed)
        already_log = False
        print(f"      Min: {series.min():.1f}  Max: {series.max():.1f}")

    print("\n[2/5] FCM + WES preprocessing …")
    pn_stats = _build_pn_norm(
        series, n_clusters, wes_alpha, already_log, label="General"
    )
    predictors, Pn_norm = pn_stats["predictors"], pn_stats["Pn_norm"]

    print(f"\n[3/5] Building sequences (lookback={lookback}) …")
    X, y = make_sequences(Pn_norm, lookback=lookback)
    split = int(len(X) * train_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"      Total: {len(X)}  ->  Train: {len(X_train)}  |  Test: {len(X_test)}")

    print(f"\n[4/5] Training LSTM (hidden={lstm_hidden}, lr={lr}, epochs={epochs}) …")
    model   = build_lstm(num_hidden=lstm_hidden, dropout=lstm_dropout)
    history = train_model(
        model, X_train, y_train,
        epochs=epochs, batch_size=batch_size,
        lr=lr, weight_decay=weight_decay, patience=patience, device=device,
    )

    print("\n[5/5] Evaluating …")
    train_pred    = predict(model, X_train, device=device)
    test_pred     = predict(model, X_test,  device=device)
    metrics_train = evaluate(y_train, train_pred, "Pre-train - Training")
    metrics_test  = evaluate(y_test,  test_pred,  "Pre-train - Test")

    plot_results(
        raw_series=series,   Pn_norm=Pn_norm,
        train_true=y_train,  train_pred=train_pred,
        test_true=y_test,    test_pred=test_pred,
        metrics_train=metrics_train, metrics_test=metrics_test,
        predictors=predictors, history=history,
        save_dir=save_dir,   target_col=target_col,
    )

    if save_path:
        save_model(model, save_path, n_clusters=n_clusters, wes_alpha=wes_alpha,
                   centres=pn_stats["centres"], pn_min=pn_stats["pn_min"],
                   pn_max=pn_stats["pn_max"], lookback=lookback)

    return model


# ──────────────────────────────────────────────────────────────────────────────
# 16.  Phase 2 - Fine-tune on IoT traffic
# ──────────────────────────────────────────────────────────────────────────────

def finetune(
    data_path: str,
    model: TrafficLSTM | None = None,
    *,
    model_path: str | None = None,
    target_col: str = "Flow Bytes/s",
    time_col: str | None = None,
    filter_outliers: bool = False,
    use_preprocessing: bool = True,
    n_clusters: int = 5,
    wes_alpha: float = 0.5,
    lookback: int = 24,
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    head_epochs: int = 20,
    head_lr: float = 5e-4,
    full_epochs: int = 20,
    full_lr: float = 1e-4,
    full_weight_decay: float = 1e-5,
    batch_size: int = 64,
    train_ratio: float = 0.8,
    patience: int = 8,
    seed: int = 42,
    save_path: str | None = None,
    save_dir: str = "outputs/finetune",
) -> TrafficLSTM:
    """
    Fine-tune a pre-trained model on IoT network traffic.

    Two-stage strategy
    ------------------
    Stage A (head-only):  Freeze LSTM layers; train fc1 + fc2 for head_epochs.
                          Adapts the output scale without corrupting temporal
                          representations learned from general traffic.

    Stage B (full):       Unfreeze all layers; train for full_epochs at a low LR
                          so the LSTMs gently adapt to IoT-specific dynamics.
                          Set full_epochs=0 to skip (recommended for small IoT
                          datasets to avoid overfitting).

    Why FCM is re-run on IoT data
    ------------------------------
    IoT flows are low-bandwidth, periodic, and protocol-uniform - fundamentally
    different cluster structure from general internet traffic.  Reusing general
    centroids would produce a distorted Pn signal before the LSTM sees it.

    Parameters
    ----------
    data_path  : Path to IoT-traffic CSV.
    model      : Pre-trained TrafficLSTM instance  (pass this OR model_path).
    model_path : Path to saved .pt weights  (used when model is None).
    save_path  : Where to write fine-tuned weights (.pt).

    Returns
    -------
    Fine-tuned TrafficLSTM.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _device()

    print("=" * 62)
    print("  PHASE 2 - Fine-tune on IoT Traffic")
    print(f"  Device: {device}")
    print("=" * 62)

    if model is None:
        if model_path is None:
            raise ValueError("Provide either `model` or `model_path`.")
        print(f"\n[0] Loading pre-trained weights from '{model_path}' …")
        model = load_model(model_path, num_hidden=lstm_hidden, dropout=lstm_dropout)

    print(f"\n[1/5] Loading IoT traffic from '{data_path}' …")
    series = load_from_csv(
        data_path,
        target_col=target_col,
        time_col=time_col,
        filter_outliers=filter_outliers,
        use_preprocessing=use_preprocessing,
    )
    already_log = use_preprocessing

    print("\n[2/5] FCM + WES on IoT data (fresh clustering) …")
    pn_stats = _build_pn_norm(
        series, n_clusters, wes_alpha, already_log, label="IoT"
    )
    predictors, Pn_norm = pn_stats["predictors"], pn_stats["Pn_norm"]

    print(f"\n[3/5] Building sequences (lookback={lookback}) …")
    X, y = make_sequences(Pn_norm, lookback=lookback)
    split = int(len(X) * train_ratio)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"      Total: {len(X)}  ->  Train: {len(X_train)}  |  Test: {len(X_test)}")

    print(f"\n[4/5] Stage A - Head-only fine-tune "
          f"(epochs={head_epochs}, lr={head_lr}) …")
    history_a = _train_head_only(
        model, X_train, y_train,
        epochs=head_epochs, batch_size=batch_size,
        lr=head_lr, weight_decay=0.0, patience=patience, device=device,
    )

    history_b: dict = {"train_loss": [], "val_loss": []}
    if full_epochs > 0:
        total = sum(p.numel() for p in model.parameters())
        print(f"\n[4b]  Stage B - Full fine-tune "
              f"(epochs={full_epochs}, lr={full_lr}, params={total:,}) …")
        history_b = train_model(
            model, X_train, y_train,
            epochs=full_epochs, batch_size=batch_size,
            lr=full_lr, weight_decay=full_weight_decay, patience=patience, device=device,
        )

    combined_history = {
        "train_loss": history_a["train_loss"] + history_b["train_loss"],
        "val_loss":   history_a["val_loss"]   + history_b["val_loss"],
    }

    print("\n[5/5] Evaluating fine-tuned model on IoT data …")
    train_pred    = predict(model, X_train, device=device)
    test_pred     = predict(model, X_test,  device=device)
    metrics_train = evaluate(y_train, train_pred, "Fine-tune - Training (IoT)")
    metrics_test  = evaluate(y_test,  test_pred,  "Fine-tune - Test (IoT)")

    plot_results(
        raw_series=series,   Pn_norm=Pn_norm,
        train_true=y_train,  train_pred=train_pred,
        test_true=y_test,    test_pred=test_pred,
        metrics_train=metrics_train, metrics_test=metrics_test,
        predictors=predictors, history=combined_history,
        save_dir=save_dir,   target_col=target_col,
    )

    if save_path:
        save_model(model, save_path, n_clusters=n_clusters, wes_alpha=wes_alpha,
                   centres=pn_stats["centres"], pn_min=pn_stats["pn_min"],
                   pn_max=pn_stats["pn_max"], lookback=lookback)

    return model


# ──────────────────────────────────────────────────────────────────────────────
# 17.  Transfer learning - end-to-end convenience wrapper
# ──────────────────────────────────────────────────────────────────────────────

def pretrain_and_finetune(
    general_data_path: str | None = None,
    iot_data_path: str | None = None,
    *,
    # Shared
    target_col: str = "Flow Bytes/s",
    time_col: str | None = None,
    use_preprocessing: bool = True,
    n_clusters: int = 5,
    wes_alpha: float = 0.5,
    lookback: int = 24,
    lstm_hidden: int = 128,
    lstm_dropout: float = 0.2,
    train_ratio: float = 0.8,
    patience: int = 8,
    seed: int = 42,
    save_dir: str = "outputs",
    # Pre-train
    pretrain_epochs: int = 60,
    pretrain_lr: float = 1e-3,
    pretrain_weight_decay: float = 1e-5,
    pretrain_batch: int = 120,
    pretrained_weights: str | None = None,  # skip Phase 1 if supplied
    # Fine-tune
    head_epochs: int = 20,
    head_lr: float = 5e-4,
    full_epochs: int = 20,
    full_lr: float = 1e-4,
    full_weight_decay: float = 1e-5,
    finetune_batch: int = 64,
) -> tuple[TrafficLSTM, dict, dict]:
    """
    Run Phase 1 (pretrain) then Phase 2 (finetune) in sequence.

    Parameters
    ----------
    general_data_path  : CSV for pre-training (None -> synthetic).
    iot_data_path      : CSV for fine-tuning  (None -> skips Phase 2).
    pretrained_weights : Path to an existing .pt file - skips Phase 1 if given.

    Returns
    -------
    (fine_tuned_model, pretrain_metrics, finetune_metrics)
    Metrics dicts are empty when the corresponding phase is skipped.
    """
    pretrain_dir    = os.path.join(save_dir, "pretrain")
    finetune_dir    = os.path.join(save_dir, "finetune")
    ckpt_pretrain   = os.path.join(save_dir, "pretrained_weights.pt")
    ckpt_finetune   = os.path.join(save_dir, "finetuned_weights.pt")

    # ── Phase 1 ───────────────────────────────────────────────────────────────
    if pretrained_weights:
        print(f"\n-> Skipping Phase 1; loading weights from '{pretrained_weights}'")
        model            = load_model(pretrained_weights, num_hidden=lstm_hidden,
                                      dropout=lstm_dropout)
        pretrain_metrics: dict = {}
    else:
        model = pretrain(
            data_path        = general_data_path,
            target_col       = target_col,
            time_col         = time_col,
            use_preprocessing= use_preprocessing,
            n_clusters       = n_clusters,
            wes_alpha        = wes_alpha,
            lookback         = lookback,
            lstm_hidden      = lstm_hidden,
            lstm_dropout     = lstm_dropout,
            epochs           = pretrain_epochs,
            batch_size       = pretrain_batch,
            lr               = pretrain_lr,
            weight_decay     = pretrain_weight_decay,
            train_ratio      = train_ratio,
            patience         = patience,
            seed             = seed,
            save_path        = ckpt_pretrain,
            save_dir         = pretrain_dir,
        )
        pretrain_metrics = {}

    # ── Phase 2 ───────────────────────────────────────────────────────────────
    if iot_data_path is None:
        print("\nNo iot_data_path supplied - skipping Phase 2.")
        return model, pretrain_metrics, {}

    model = finetune(
        data_path        = iot_data_path,
        model            = model,
        target_col       = target_col,
        time_col         = time_col,
        use_preprocessing= use_preprocessing,
        n_clusters       = n_clusters,
        wes_alpha        = wes_alpha,
        lookback         = lookback,
        lstm_hidden      = lstm_hidden,
        lstm_dropout     = lstm_dropout,
        head_epochs      = head_epochs,
        head_lr          = head_lr,
        full_epochs      = full_epochs,
        full_lr          = full_lr,
        batch_size       = finetune_batch,
        train_ratio      = train_ratio,
        patience         = patience,
        seed             = seed,
        save_path        = ckpt_finetune,
        save_dir         = finetune_dir,
    )

    print("\n" + "=" * 62)
    print("  Transfer learning complete.")
    print(f"  Pre-train weights : {ckpt_pretrain}")
    print(f"  Fine-tune weights : {ckpt_finetune}")
    print("=" * 62)

    return model, pretrain_metrics, {}


# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="FCM + WES + LSTM network traffic predictor (PyTorch)"
    )
    # ── Mode ──────────────────────────────────────────────────────────────────
    parser.add_argument("--mode", choices=["single", "transfer"], default="single",
                        help="'single' = original run_pipeline; "
                             "'transfer' = pretrain -> finetune  (default: single)")
    # ── Single-domain args ────────────────────────────────────────────────────
    parser.add_argument("--data",        type=str,   default=None,
                        help="[single] Path to CSV (omit for synthetic data)")
    parser.add_argument("--no-preproc",  action="store_true",
                        help="Skip preprocessing.py (load CSV as-is)")
    parser.add_argument("--iqr",         action="store_true",
                        help="Enable IQR outlier filtering (not recommended "
                             "for time series)")
    parser.add_argument("--epochs",      type=int,   default=100)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch",       type=int,   default=120)
    # ── Transfer learning args ────────────────────────────────────────────────
    parser.add_argument("--general",          type=str,   default=None,
                        help="[transfer] General-traffic CSV  (None -> synthetic)")
    parser.add_argument("--iot",              type=str,   default=None,
                        help="[transfer] IoT-traffic CSV")
    parser.add_argument("--pretrained",       type=str,   default=None,
                        help="[transfer] Existing .pt weights - skips Phase 1")
    parser.add_argument("--pretrain-epochs",  type=int,   default=60)
    parser.add_argument("--pretrain-lr",      type=float, default=1e-3)
    parser.add_argument("--pretrain-batch",   type=int,   default=120)
    parser.add_argument("--head-epochs",      type=int,   default=20)
    parser.add_argument("--head-lr",          type=float, default=5e-4)
    parser.add_argument("--full-epochs",      type=int,   default=20)
    parser.add_argument("--full-lr",          type=float, default=1e-4)
    parser.add_argument("--ft-batch",         type=int,   default=64)
    # ── Shared ────────────────────────────────────────────────────────────────
    parser.add_argument("--target",      type=str,   default="Flow Bytes/s")
    parser.add_argument("--time-col",    type=str,   default=None)
    parser.add_argument("--lookback",    type=int,   default= 48)
    parser.add_argument("--hidden",      type=int,   default=128)
    parser.add_argument("--dropout",     type=float, default=0.2)
    parser.add_argument("--clusters",    type=int,   default=5)
    parser.add_argument("--alpha",       type=float, default=0.5)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--patience",    type=int,   default=8)
    parser.add_argument("--save-dir",    type=str,   default="outputs")
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    if args.mode == "transfer":
        pretrain_and_finetune(
            general_data_path  = args.general,
            iot_data_path      = args.iot,
            target_col         = args.target,
            time_col           = args.time_col,
            use_preprocessing  = not args.no_preproc,
            n_clusters         = args.clusters,
            wes_alpha          = args.alpha,
            lookback           = args.lookback,
            lstm_hidden        = args.hidden,
            lstm_dropout       = args.dropout,
            train_ratio        = args.train_ratio,
            patience           = args.patience,
            seed               = args.seed,
            save_dir           = args.save_dir,
            pretrained_weights     = args.pretrained,
            pretrain_epochs        = args.pretrain_epochs,
            pretrain_lr            = args.pretrain_lr,
            pretrain_weight_decay  = args.weight_decay,
            pretrain_batch         = args.pretrain_batch,
            head_epochs            = args.head_epochs,
            head_lr                = args.head_lr,
            full_epochs            = args.full_epochs,
            full_lr                = args.full_lr,
            full_weight_decay      = args.weight_decay,
            finetune_batch         = args.ft_batch,
        )
    else:
        run_pipeline(
            data_path        = args.data,
            target_col       = args.target,
            time_col         = args.time_col,
            filter_outliers  = args.iqr,
            use_preprocessing= not args.no_preproc,
            already_log      = not args.no_preproc,
            n_clusters       = args.clusters,
            wes_alpha        = args.alpha,
            lookback         = args.lookback,
            lstm_hidden      = args.hidden,
            lstm_dropout     = args.dropout,
            epochs           = args.epochs,
            batch_size       = args.batch,
            lr               = args.lr,
            weight_decay     = args.weight_decay,
            train_ratio      = args.train_ratio,
            patience         = args.patience,
            seed             = args.seed,
            save_dir         = args.save_dir,
        )