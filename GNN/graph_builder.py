import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler, RobustScaler
from typing import Tuple

from preprocessing import preprocess, TARGET_COLUMNS
from features import time_based_split
from slice_labeling import SLICE_COLUMN, SLICE_CLASSES, SLICE_TO_IDX

# Re-exported here so callers (train_gnn.py, train_fused.py,
# predict_fused.py) can do `from graph_builder import TARGET_COLS` without
# needing to know the target list actually lives in preprocessing.py.
TARGET_COLS = TARGET_COLUMNS


# =========================
# NODE FEATURE COLUMNS
# =========================
# No Active/Idle columns - broken in the source data, see
# preprocessing.NUMERICAL_FEATURES.
NODE_FEATURE_COLS_SRC = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Bwd IAT Mean", "Bwd IAT Std",
]

NODE_FEATURE_COLS_DST = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Std",
]

EDGE_FEATURE_COLS = [
    "Flow Bytes/s", "Flow Packets/s", "Flow Duration",
    "Flow IAT Std",
]

# One name per node feature column, in build_node_features' order.
NODE_FEATURE_NAMES = ([f"src {c}" for c in NODE_FEATURE_COLS_SRC]
                      + [f"dst {c}" for c in NODE_FEATURE_COLS_DST])


# =========================
# IP -> NODE INDEX
# =========================
def build_ip_index(df: pd.DataFrame) -> dict:
    all_ips = pd.concat([df["Source IP"], df["Destination IP"]]).unique()
    return {ip: idx for idx, ip in enumerate(all_ips)}


# =========================
# NODE FEATURES
# =========================
def build_node_features(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    n_nodes = len(ip_to_idx)
    n_src = len(NODE_FEATURE_COLS_SRC)
    n_dst = len(NODE_FEATURE_COLS_DST)
    node_features = np.zeros((n_nodes, n_src + n_dst))

    src_agg = df.groupby("Source IP")[NODE_FEATURE_COLS_SRC].mean()
    for ip, row in src_agg.iterrows():
        if ip in ip_to_idx:
            node_features[ip_to_idx[ip], :n_src] = row.values

    dst_agg = df.groupby("Destination IP")[NODE_FEATURE_COLS_DST].mean()
    for ip, row in dst_agg.iterrows():
        if ip in ip_to_idx:
            node_features[ip_to_idx[ip], n_src:] = row.values

    return torch.tensor(node_features, dtype=torch.float)


def node_feature_ranges(graphs, node_scaler, quantiles=(0.005, 0.995)) -> dict:
    """
    Training range of every node feature: the given quantiles over all
    active (train_mask) nodes of `graphs`, in the pipeline's unscaled space
    (log1p'd where preprocessing applies it). train_fused.py stores this in
    the checkpoint; predict_fused.check_input_ranges compares live windows
    against it.
    """
    x = np.concatenate([node_scaler.inverse_transform(g.x[g.train_mask].cpu().numpy())
                        for g in graphs])
    low, high = np.quantile(x, quantiles, axis=0)
    return {"features": NODE_FEATURE_NAMES, "quantiles": list(quantiles),
            "low": low.tolist(), "high": high.tolist()}


# =========================
# INVERSE TARGET SCALER (with optional expm1)
# =========================
def inverse_target_scaler(y: torch.Tensor, scaler: StandardScaler, apply_expm1: bool = False) -> torch.Tensor:
    y_orig = scaler.inverse_transform(y.detach().cpu().numpy())
    if apply_expm1:
        y_orig = np.expm1(y_orig)
    return torch.tensor(y_orig, dtype=torch.float)


# =========================
# EDGE INDEX + FEATURES (UNDIRECTED + SELF‑LOOPS)
# =========================
def build_edges(df: pd.DataFrame, ip_to_idx: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    valid_mask = (df["Source IP"].isin(ip_to_idx) & df["Destination IP"].isin(ip_to_idx))
    df_valid = df[valid_mask]

    src = df_valid["Source IP"].map(ip_to_idx).values
    dst = df_valid["Destination IP"].map(ip_to_idx).values

    # Original directed edges
    edge_index = torch.tensor(np.stack([src, dst], axis=0), dtype=torch.long)
    edge_attr = torch.tensor(df_valid[EDGE_FEATURE_COLS].values.astype(float), dtype=torch.float)

    # Reverse edges (undirected)
    edge_index_rev = edge_index.flip(0)
    edge_attr_rev = edge_attr.clone()
    edge_index = torch.cat([edge_index, edge_index_rev], dim=1)
    edge_attr = torch.cat([edge_attr, edge_attr_rev], dim=0)

    # Self‑loops
    n_nodes = len(ip_to_idx)
    loop_idx = torch.arange(n_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    loop_attr = torch.zeros((n_nodes, len(EDGE_FEATURE_COLS)), dtype=torch.float)
    edge_index = torch.cat([edge_index, loop_idx], dim=1)
    edge_attr = torch.cat([edge_attr, loop_attr], dim=0)

    return edge_index, edge_attr


# =========================
# EDGE WEIGHTS (matching order: original, reverse, self‑loop)
# =========================
def build_edge_weights(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    valid_mask = (df["Source IP"].isin(ip_to_idx) & df["Destination IP"].isin(ip_to_idx))
    df_v = df[valid_mask]

    raw = df_v["Flow Bytes/s"].values.astype(float)
    w_min, w_max = raw.min(), raw.max()
    norm = (raw - w_min) / (w_max - w_min) if w_max > w_min else np.ones_like(raw)

    # Duplicate for reverse edges
    rev = norm.copy()
    # Self‑loop weights = 1.0
    n_nodes = len(ip_to_idx)
    loop = np.ones(n_nodes)

    all_weights = np.concatenate([norm, rev, loop])
    return torch.tensor(all_weights, dtype=torch.float)


# =========================
# TARGET: mean of each target column per source node
# =========================
def build_node_targets(df: pd.DataFrame, ip_to_idx: dict,
                       target_cols: list[str] = None) -> torch.Tensor:
    """
    Returns shape (n_nodes, len(target_cols)), column order matching
    target_cols (defaults to graph_builder.TARGET_COLS, i.e.
    preprocessing.TARGET_COLUMNS: [TotLen Fwd Pkts, TotLen Bwd Pkts,
    Flow IAT Mean (latency proxy), Flow IAT Std (jitter proxy),
    Pkt Len Mean, Pkt Len Std, Pkt Len Var]).

    Same "mean over the future window, per Source IP" aggregation
    previously used for Flow Bytes/s alone - extended to every target
    column so all seven get identical treatment (same window, same
    aggregation, same scaler machinery) rather than a bespoke path.
    An empty target_df (predict_fused.py's inference-time placeholder)
    still produces an all-zero (n_nodes, len(target_cols)) tensor, same
    as before.
    """
    if target_cols is None:
        target_cols = TARGET_COLS
    n_nodes = len(ip_to_idx)
    targets = np.zeros((n_nodes, len(target_cols)))
    agg = df.groupby("Source IP")[target_cols].mean()
    for ip, row in agg.iterrows():
        if ip in ip_to_idx:
            targets[ip_to_idx[ip], :] = row.values
    return torch.tensor(targets, dtype=torch.float)


# =========================
# TARGET: mode of Slice per source node (categorical, optional)
# =========================
def build_node_slice_targets(df: pd.DataFrame, ip_to_idx: dict) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (y_slice, slice_mask):
      y_slice     - (n_nodes,) long tensor, class index per SLICE_TO_IDX,
                    -1 where no valid slice label is available.
      slice_mask  - (n_nodes,) bool tensor, True only for nodes with a
                    valid slice label (use this, not train_mask, when
                    computing classification loss/metrics — a node can be
                    a valid regression target for this window without
                    having a resolvable slice, e.g. its device label was
                    "Unknown").

    Same "aggregate over the future window, per Source IP" pattern as
    build_node_targets, but aggregates via MODE (most frequent slice)
    since this is categorical, not a mean. If df has no SLICE_COLUMN
    (slice_labeling.label_slices wasn't run upstream — see
    preprocessing.preprocess_df's include_slice_label flag), returns an
    all-invalid mask so callers can skip the classification loss term
    entirely instead of crashing.
    """
    n_nodes = len(ip_to_idx)
    y_slice = torch.full((n_nodes,), -1, dtype=torch.long)
    slice_mask = torch.zeros(n_nodes, dtype=torch.bool)

    if SLICE_COLUMN not in df.columns or len(df) == 0:
        return y_slice, slice_mask

    def _mode(s: pd.Series):
        vc = s.value_counts()
        return vc.idxmax() if len(vc) else None

    modes = df.groupby("Source IP")[SLICE_COLUMN].agg(_mode)
    for ip, label in modes.items():
        if ip in ip_to_idx and label in SLICE_TO_IDX:
            idx = ip_to_idx[ip]
            y_slice[idx] = SLICE_TO_IDX[label]
            slice_mask[idx] = True
    return y_slice, slice_mask


# =========================
# TRAIN MASK (nodes that appear as source)
# =========================
def build_train_mask(df: pd.DataFrame, ip_to_idx: dict) -> torch.Tensor:
    n_nodes = len(ip_to_idx)
    mask = torch.zeros(n_nodes, dtype=torch.bool)
    for ip in df["Source IP"].unique():
        if ip in ip_to_idx:
            mask[ip_to_idx[ip]] = True
    return mask


# =========================
# SCALERS (node, edge, target)
# =========================
def fit_scaler(x: torch.Tensor):
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x.cpu().numpy())
    return torch.tensor(x_scaled, dtype=torch.float), scaler
    scaler = RobustScaler()
    x_scaled = scaler.fit_transform(x.cpu().numpy())
    return torch.tensor(x_scaled, dtype=torch.float), scaler

def apply_scaler(x: torch.Tensor, scaler: StandardScaler):
    return torch.tensor(scaler.transform(x.cpu().numpy()), dtype=torch.float)

def fit_edge_scaler(attr: torch.Tensor):
    scaler = RobustScaler()
    scaled = scaler.fit_transform(attr.cpu().numpy())
    return torch.tensor(scaled, dtype=torch.float), scaler

def apply_edge_scaler(attr: torch.Tensor, scaler: RobustScaler):
    return torch.tensor(scaler.transform(attr.cpu().numpy()), dtype=torch.float)

def fit_target_scaler(y: torch.Tensor):
    scaler = StandardScaler()
    y_scaled = scaler.fit_transform(y.cpu().numpy())
    return torch.tensor(y_scaled, dtype=torch.float), scaler

def apply_target_scaler(y: torch.Tensor, scaler: StandardScaler):
    return torch.tensor(scaler.transform(y.cpu().numpy()), dtype=torch.float)


# =========================
# STATIC GRAPH CONVERSION (df -> single graph)
# =========================
def df_to_graph(df: pd.DataFrame, ip_to_idx: dict,
                node_scaler=None, edge_scaler=None, target_scaler=None,
                fit=False):
    x = build_node_features(df, ip_to_idx)
    edge_index, edge_attr = build_edges(df, ip_to_idx)
    edge_weight = build_edge_weights(df, ip_to_idx)
    y = build_node_targets(df, ip_to_idx)
    mask = build_train_mask(df, ip_to_idx)

    if fit:
        x, node_scaler = fit_scaler(x)
        edge_attr, edge_scaler = fit_edge_scaler(edge_attr)
        y, target_scaler = fit_target_scaler(y)
    else:
        if node_scaler is not None:
            x = apply_scaler(x, node_scaler)
        if edge_scaler is not None:
            edge_attr = apply_edge_scaler(edge_attr, edge_scaler)
        if target_scaler is not None:
            y = apply_target_scaler(y, target_scaler)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                edge_weight=edge_weight, y=y, train_mask=mask,
                num_nodes=len(ip_to_idx))
    return data, node_scaler, edge_scaler, target_scaler


# =========================
# PIPELINE: CSV -> 3 GRAPHS (static split)
# =========================
def build_graph_splits(data_path: str):
    df = preprocess(data_path)
    train_df, val_df, test_df = time_based_split(df)
    ip_to_idx = build_ip_index(df)
    print(f"Total unique IPs (nodes): {len(ip_to_idx)}")

    train_data, ns, es, ts = df_to_graph(train_df, ip_to_idx, fit=True)
    val_data,   _, _, _ = df_to_graph(val_df, ip_to_idx, node_scaler=ns, edge_scaler=es, target_scaler=ts)
    test_data,  _, _, _ = df_to_graph(test_df, ip_to_idx, node_scaler=ns, edge_scaler=es, target_scaler=ts)
    return train_data, val_data, test_data, ip_to_idx, ns, es, ts


# =========================
# WINDOWED GRAPH BUILDER
# =========================
def window_to_graph(feature_df, target_df, ip_to_idx,
                    node_scaler=None, edge_scaler=None, target_scaler=None,
                    fit=False, context_vec=None):
    """
    context_vec : Optional 1-D array (num_hidden//2,) - the LSTM's
                  attention-pooled context as-of this window's boundary
                  (see fusion.py). Stored as data.context, shape (1, D),
                  which PyG's DataLoader batches into (batch_size, D);
                  gather per-node via data.context[data.batch] in the model.
    """
    x = build_node_features(feature_df, ip_to_idx)
    edge_index, edge_attr = build_edges(feature_df, ip_to_idx)
    edge_weight = build_edge_weights(feature_df, ip_to_idx)
    mask = build_train_mask(feature_df, ip_to_idx)
    y = build_node_targets(target_df, ip_to_idx)
    y_slice, slice_mask = build_node_slice_targets(target_df, ip_to_idx)

    # Regression mask: nodes active in BOTH the feature window and the
    # target horizon. A node that was a source in feature_df but sent
    # nothing in target_df gets y=0 for every target from
    # build_node_targets - that 0 means "no traffic", not "IAT/packet
    # length/volume of 0", and training on it (~35% of masked targets on
    # iot_flows.csv) taught the model to predict 0. train_mask itself is
    # left as-is: predict_fused.py uses it (with an empty target_df) to
    # decide which nodes get a prediction, so inference is unchanged.
    reg_mask = mask & build_train_mask(target_df, ip_to_idx)

    if fit:
        x, node_scaler = fit_scaler(x)
        edge_attr, edge_scaler = fit_edge_scaler(edge_attr)
        # Fit on real measurements only - fitting on every node's row
        # (mostly placeholder zeros for nodes not active in this window)
        # would drag the scaler's mean/std towards 0.
        _, target_scaler = fit_target_scaler(y[reg_mask] if bool(reg_mask.any()) else y)
        y = apply_target_scaler(y, target_scaler)
    else:
        if node_scaler is not None:
            x = apply_scaler(x, node_scaler)
        if edge_scaler is not None:
            edge_attr = apply_edge_scaler(edge_attr, edge_scaler)
        if target_scaler is not None:
            y = apply_target_scaler(y, target_scaler)

    kwargs = {}
    if context_vec is not None:
        kwargs["context"] = torch.tensor(context_vec, dtype=torch.float).unsqueeze(0)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr,
                edge_weight=edge_weight, y=y, train_mask=mask, reg_mask=reg_mask,
                y_slice=y_slice, slice_mask=slice_mask,
                num_nodes=len(ip_to_idx), **kwargs)
    return data, node_scaler, edge_scaler, target_scaler


def build_windowed_graphs_from_df(
    df: pd.DataFrame,
    window_size: int = 750,
    ip_to_idx: dict = None,
    lstm_model=None,
    lstm_series: np.ndarray = None,
    lstm_lookback: int = 50,
    lstm_device=None,
    horizon_seconds: float = None,
    existing_scalers: tuple = None,
    stride: int | None = None,
):
    """
    Same windowing logic as build_windowed_graphs, but takes an
    already-preprocessed dataframe directly instead of re-running
    preprocess() internally. Use this (not build_windowed_graphs) for
    fusion, so the GNN's flow index and the LSTM's series index are
    guaranteed to refer to the same dataframe - see fusion.load_canonical_df.

    existing_scalers: optional (node_scaler, edge_scaler, target_scaler)
    tuple. Default None -> original behavior, fit fresh scalers on the
    first train window (what training does). Pass a checkpoint's
    persisted scalers here instead to APPLY them to every window without
    refitting - this is what re-evaluating an already-trained checkpoint
    needs, since fitting fresh scalers would silently put the model's
    eval-time inputs on a different scale than it was trained on, making
    any R2/MAE comparison meaningless even though nothing would error.
    Train/val/test are still split the same 80/10/10 way either way, so
    scores stay comparable to what training originally reported for the
    same underlying data.

    Target horizon
    ---------------
    horizon_seconds=None (default) - ORIGINAL behavior. Window i's target
    is simply the next window_size flows (df.iloc[i+window_size:i+2*window_size]).
    A flow-count horizon: real-world duration varies with traffic density.

    horizon_seconds=300.0 - target for window i is instead "mean Flow
    Bytes/s per source node over the real 60 seconds immediately following
    this window's last flow" (requires df["Timestamp"]). Same idle-vs-
    censored distinction as network_traffic_model.build_next_interval_targets:
    a node with zero flows in that 60s gets target 0.0 (a real, informative
    "no traffic predicted" label) and is KEPT; but a window whose 60s
    horizon runs past the last observed timestamp is CENSORED (we don't
    actually know what happened there) and is dropped entirely, not
    zero-filled. Once one window is censored, every later window is too
    (timestamps only increase), so window construction stops there.

    The feature window (node features / graph structure) is unaffected
    either way - still exactly window_size flows, same as always. Only
    what counts as "the future" changes. This keeps the input side
    immune to the sparsity problem that broke the original time-bucket
    approach, while making the actual forecast horizon a real 60 seconds
    instead of a flow-count-dependent, density-dependent span.

    Optional LSTM fusion
    ---------------------
    Pass lstm_model + lstm_series (the same "Flow Bytes/s" series, in the
    same flow order as `df`) to attach an as-of context vector to every
    window's Data object as `data.context`. The as-of boundary for window i
    is flow index i+window_size - the last feature flow before the target
    (whichever horizon mode is used), which is exactly the point the LSTM
    should summarize "recent dynamics" as of.

    If lstm_model/lstm_series are None, behaves exactly like before
    (data.context is simply absent).

    Overlapping windows (stride)
    ------------------------------
    stride : Step between consecutive window START indices, in flows.
        None (default) -> stride = window_size, i.e. the ORIGINAL
        non-overlapping behavior - fully unchanged for any existing
        caller that doesn't pass this.

        A stride < window_size produces overlapping windows - more
        windows from the same amount of data. This matters because
        window count is capped at roughly total_flows / window_size
        under the old scheme, and with real datasets that's often only
        a couple hundred windows total - meaning val/test sets of ~20
        windows, which is too few for R2 (dominated by squared error on
        the largest few points) or early-stopping decisions to be
        stable run-to-run. A smaller stride directly fixes that, at the
        cost of adjacent windows sharing flows (correlated, not
        independent, samples).

        To keep train/val/test NON-overlapping WITH EACH OTHER (only
        windows within the same split may share flows), splitting is
        done by flow index (80%/90% of the dataframe) with a purge gap
        on each side of a split boundary - any window whose feature or
        target range would cross into another split's purge zone is
        dropped rather than assigned to either side. The purge width is
        the LARGEST span (target-end minus feature-start) actually
        observed across all candidate windows, not a fixed window_size -
        in horizon_seconds mode a window's target reaches however many
        flows occur in the next horizon_seconds of real time, which can
        be far more than window_size flows if traffic is dense, so a
        fixed window_size gap would under-purge and let a val/test
        window silently share flows with a training window. This is
        standard practice for evaluating overlapping/sliding-window time
        series splits (avoids val/test metrics looking better than the
        model would do on genuinely unseen data). Only kicks in when
        stride < window_size; the stride=window_size default keeps the
        exact original pair-count-based split unchanged.
    """
    print(f"Total flows: {len(df)}")
    if ip_to_idx is None:
        ip_to_idx = build_ip_index(df)
    print(f"Total unique nodes: {len(ip_to_idx)}")

    pairs, boundaries, (train_sel, val_sel, test_sel) = split_window_pairs(
        df, window_size, horizon_seconds=horizon_seconds, stride=stride)

    contexts = None
    if lstm_model is not None:
        if lstm_series is None:
            raise ValueError("lstm_series is required when lstm_model is given.")
        from fusion import extract_context_at_indices
        boundaries_arr = np.array(boundaries, dtype=np.int64)
        contexts = extract_context_at_indices(
            lstm_model, lstm_series, boundaries_arr,
            lookback=lstm_lookback, device=lstm_device,
        )
        print(f"LSTM context attached: {contexts.shape[0]} windows x {contexts.shape[1]} dims")

    def ctx_at(idxs):
        return [contexts[k] for k in idxs] if contexts is not None else [None] * len(idxs)

    train_pairs = [pairs[k] for k in train_sel]
    val_pairs   = [pairs[k] for k in val_sel]
    test_pairs  = [pairs[k] for k in test_sel]
    train_ctx = ctx_at(train_sel)
    val_ctx   = ctx_at(val_sel)
    test_ctx  = ctx_at(test_sel)

    # Fit scalers on first train window - UNLESS the caller already has
    # persisted scalers from a checkpoint (existing_scalers), in which
    # case every window (including the first) is converted with `fit=False`
    # and those scalers applied, never refit.
    if existing_scalers is not None:
        ns, es, ts = existing_scalers
    else:
        first_feat, first_tgt = train_pairs[0]
        _, ns, es, ts = window_to_graph(first_feat, first_tgt, ip_to_idx,
                                        fit=True, context_vec=train_ctx[0])

    def convert(pairs, ctxs):
        graphs = []
        for (f, t), c in zip(pairs, ctxs):
            g, _, _, _ = window_to_graph(f, t, ip_to_idx,
                                         node_scaler=ns, edge_scaler=es, target_scaler=ts,
                                         context_vec=c)
            graphs.append(g)
        return graphs

    train_graphs = convert(train_pairs, train_ctx)
    val_graphs = convert(val_pairs, val_ctx)
    test_graphs = convert(test_pairs, test_ctx)

    print(f"Nodes/graph: {train_graphs[0].num_nodes} | Edges/graph: {train_graphs[0].num_edges}")
    return train_graphs, val_graphs, test_graphs, ip_to_idx, ns, es, ts


def split_window_pairs(df: pd.DataFrame, window_size: int,
                       horizon_seconds: float = None, stride: int | None = None):
    """
    The (feature_df, target_df) window pairs build_windowed_graphs_from_df
    turns into graphs, and their train/val/test split - see that function's
    docstring for the horizon and stride semantics. Returns
    (pairs, boundaries, (train_sel, val_sel, test_sel)): boundaries[k] is
    pair k's as-of flow index (where the LSTM context is taken), and the
    *_sel lists index into pairs. Kept separate so code that must score
    exactly the GNN's windows (benchmark.py's baselines) uses this split
    instead of a copy of it that could drift.
    """
    n = len(df)
    step = stride if stride is not None else window_size
    overlapping = step < window_size
    pairs = []
    boundaries = []
    starts = []  # window start flow index - used by the overlapping-split logic below
    ends = []    # furthest flow index this window's target reaches

    if horizon_seconds is None:
        # Original behavior: target = next window_size flows.
        for i in range(0, n - window_size, step):
            current = df.iloc[i:i + window_size]
            nxt = df.iloc[i + window_size:i + 2 * window_size]
            if len(nxt) < window_size:
                break
            pairs.append((current, nxt))
            boundaries.append(i + window_size)  # last feature-flow index of this window
            starts.append(i)
            ends.append(i + 2 * window_size)
    else:
        # Time-based target: next `horizon_seconds` of real time.
        if "Timestamp" not in df.columns:
            raise ValueError(
                "horizon_seconds requires df['Timestamp'] - make sure the "
                "dataframe went through preprocessing.py's clean_data(), "
                "which parses and retains it."
            )
        ts_vals = pd.to_datetime(df["Timestamp"]).values.astype("datetime64[ns]")
        last_ts = ts_vals[-1]
        horizon_ns = np.timedelta64(int(round(horizon_seconds * 1e9)), "ns")

        for i in range(0, n - window_size, step):
            boundary_idx = i + window_size - 1
            boundary_ts = ts_vals[boundary_idx]
            end_ts = boundary_ts + horizon_ns
            if end_ts > last_ts:
                # Censored: we don't actually know what happened after the
                # data ends. Timestamps only increase, so every later
                # window is censored too - stop here, don't zero-fill.
                print(f"  Stopping at window {len(pairs)}: 60s horizon runs "
                      f"past last observed timestamp ({last_ts}).")
                break
            current = df.iloc[i:i + window_size]
            lo = np.searchsorted(ts_vals, boundary_ts, side="right")
            hi = np.searchsorted(ts_vals, end_ts, side="right")
            nxt = df.iloc[lo:hi]  # may be empty - a genuinely idle 60s, kept
            pairs.append((current, nxt))
            boundaries.append(i + window_size)
            starts.append(i)
            ends.append(hi)
        print(f"Time-based targets: horizon={horizon_seconds}s | "
              f"windows with 0 future flows (idle, kept): "
              f"{sum(1 for _, nxt in pairs if len(nxt) == 0)}/{len(pairs)}")
    print(f"Total window pairs: {len(pairs)}")

    if len(pairs) < 3:
        raise ValueError("Not enough windows for train/val/test split.")

    n_w = len(pairs)

    if not overlapping:
        # Original behavior, unchanged: contiguous 80/10/10 split by pair
        # count (identical result to the old pairs[:train_end] slicing).
        train_end = int(n_w * 0.8)
        val_end   = int(n_w * 0.9)
        train_sel = list(range(0, train_end))
        val_sel   = list(range(train_end, val_end))
        test_sel  = list(range(val_end, n_w))
    else:
        # Overlapping windows: split by FLOW INDEX with a purge gap on each
        # side of a split boundary - see the stride section of this
        # function's docstring for why.
        #
        # Purge width = the largest span (target-end minus feature-start)
        # actually observed across all candidate windows, NOT a fixed
        # window_size. In flow-count mode every window spans exactly
        # 2*window_size, so this reduces to that. In horizon_seconds mode
        # a window's target reaches however many flows occur in the next
        # horizon_seconds of real time - that can be much more than
        # window_size flows if traffic is dense, and window_size alone
        # would under-purge and let a val/test window silently share
        # flows with a training window.
        flow_train_end = int(n * 0.8)
        flow_val_end   = int(n * 0.9)
        purge = max((e - s for s, e in zip(starts, ends)), default=window_size)
        train_sel, val_sel, test_sel = [], [], []
        for k, (s, e) in enumerate(zip(starts, ends)):
            if e <= flow_train_end - purge:
                train_sel.append(k)
            elif s >= flow_train_end + purge and e <= flow_val_end - purge:
                val_sel.append(k)
            elif s >= flow_val_end + purge:
                test_sel.append(k)
            # else: straddles a split boundary's purge zone - dropped
        dropped = n_w - len(train_sel) - len(val_sel) - len(test_sel)
        print(f"Overlapping windows (stride={step}, purge={purge} flows): "
              f"{n_w} candidates -> "
              f"train={len(train_sel)} val={len(val_sel)} test={len(test_sel)} "
              f"({dropped} dropped for straddling a split's purge zone)")
        if not val_sel or not test_sel:
            # Purge zone (driven by window_size + how many flows land in
            # horizon_seconds of real time - see docstring above) is wider
            # than the 10%-wide val/test slices this dataset's flow count
            # currently supports - e.g. a live/growing Influx dataset that
            # hasn't accumulated as many flows as the CSV path yet. Rather
            # than hard-failing the whole run, fall back to a contiguous
            # 80/10/10-by-pair-count split over windows that share no flow
            # (features or target) with each other. Splitting the
            # overlapping candidates themselves by count would put windows
            # that share flows on both sides of a split boundary. This
            # trades away the "overlapping windows" benefit ONLY for this
            # run, on THIS dataset - it doesn't silently change
            # window_size/horizon, and a larger/denser dataset (e.g. once
            # EngineFlow.py has written more flows) will naturally satisfy
            # the purge math on a later run and go back to using the real
            # overlapping split above without any code or flag changes.
            disjoint, last_end = [], -1
            for k, (s, e) in enumerate(zip(starts, ends)):
                if s >= last_end:
                    disjoint.append(k)
                    last_end = e
            print(
                f"WARNING: purge gap ({purge} flows on each side of the "
                f"80%/90% split points) left val or test with 0 windows "
                f"(val={len(val_sel)}, test={len(test_sel)}) - this dataset "
                f"({n} flows) is too small relative to window_size for an "
                f"overlapping split at stride={step}. Falling back to "
                f"{len(disjoint)} of the {n_w} windows that share no flows, "
                f"split 80/10/10 by count, instead of failing outright. To "
                f"get real overlapping windows again: lower --window-size / "
                f"--horizon-seconds, or let more data accumulate."
            )
            if len(disjoint) < 3:
                raise ValueError("Not enough non-overlapping windows for train/val/test split.")
            # At least one window each in val and test.
            train_end = min(int(len(disjoint) * 0.8), len(disjoint) - 2)
            val_end   = max(train_end + 1, min(int(len(disjoint) * 0.9), len(disjoint) - 1))
            train_sel = disjoint[:train_end]
            val_sel   = disjoint[train_end:val_end]
            test_sel  = disjoint[val_end:]

    print(f"Train: {len(train_sel)} | Val: {len(val_sel)} | Test: {len(test_sel)}")
    return pairs, boundaries, (train_sel, val_sel, test_sel)


def build_windowed_graphs(data_path: str | None = None, window_size: int = 1000,
                          horizon_seconds: float | None = None,
                          stride: int | None = None):
    """Entry point for the non-fused GNN path (no LSTM fusion). For fusion,
    use fusion.load_canonical_df() + build_windowed_graphs_from_df() instead,
    so the LSTM and GNN share one preprocess() call.

    data_path=None (default) - reads gnn_config.DATA_SOURCE ("csv" or
    "influx") via gnn_config.get_dataframe(), same as fusion.load_canonical_df.
    data_path="some/file.csv" - unchanged explicit-CSV behavior.

    horizon_seconds - MUST match whatever train_fused.py's
    run_fused_training() is called with.
    Defaulting this to None while train_fused.py defaults to
    600.0 silently compares two different prediction targets (next
    window_size flows vs next horizon_seconds of wall-clock time) - any R2/
    MAE difference then reflects the different target definitions
    at least as much as it reflects whether fusion actually helps. See
    build_windowed_graphs_from_df's "Target horizon" docstring section for
    what each mode means.

    stride - same MUST-match caveat as horizon_seconds, and same meaning
    as build_windowed_graphs_from_df's stride parameter (None = original
    non-overlapping behavior; stride < window_size = overlapping windows
    for a larger train/val/test set from the same data). See that
    function's "Overlapping windows (stride)" docstring section."""
    if data_path is not None:
        df = preprocess(data_path)
    else:
        import gnn_config
        from preprocessing import preprocess_df
        df = preprocess_df(gnn_config.get_dataframe())
    return build_windowed_graphs_from_df(df, window_size=window_size,
                                         horizon_seconds=horizon_seconds,
                                         stride=stride)


# =========================
# VALIDATION (optional)
# =========================
def validate_graph(data: Data, name=""):
    print(f"\n[{name.upper()}] Nodes: {data.num_nodes}, Edges: {data.num_edges}")
    assert not torch.isnan(data.x).any() and not torch.isinf(data.x).any()
    assert not torch.isnan(data.y).any()
    assert not torch.isnan(data.edge_attr).any()
    print("Validation passed.")


if __name__ == "__main__":
    # Note: this previously called an undefined build_graph_splits() — fixed
    # to call build_windowed_graphs(), which is what actually exists here.
    # data_path=None means it reads gnn_config.DATA_SOURCE ("csv" or
    # "influx") instead of hardcoding a CSV path.
    train, val, test, idx, ns, es, ts = build_windowed_graphs(data_path=None)
    validate_graph(train[0], "train")
    validate_graph(val[0], "val")
    validate_graph(test[0], "test")