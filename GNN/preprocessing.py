import pandas as pd
import numpy as np

from slice_labeling import SLICE_COLUMN, label_slices


# Used features
# "Fwd IAT Mean" removed — correlation with "Flow IAT Mean" = 1.0 (redundant)
#
# TotLen Fwd Pkts / TotLen Bwd Pkts / Pkt Len Mean / Pkt Len Std / Pkt Len Var
# added alongside the pre-existing Flow IAT Mean/Std so all five of the new
# TARGET_COLUMNS (see below) are guaranteed to survive select_features() -
# both as a PAST-window input feature and, via graph_builder.build_node_targets,
# as a FUTURE-window aggregated target. Without being listed here they'd be
# dropped by select_features() and build_node_targets() would KeyError on the
# target dataframe.
#
# "Active Mean/Std" and "Idle Mean/Std" are deliberately NOT features: in
# iot_flows.csv Active is 0 for every flow, and whenever a flow had an idle
# period CICFlowMeter wrote the flow's own Unix timestamp (us) into Idle
# instead of the idle time (68% of flows) - the real idle durations are
# lost, and no live source (an ns-3 export, say) can reproduce that value.
NUMERICAL_FEATURES = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
]

# Features with high zero ratio — used for imputation and row filtering.
# Idle Mean/Std stay here although they are no longer features: the row
# filter only asks whether they are zero (= no idle period), which the
# timestamp bug above doesn't affect, and keeping them keeps the filtered
# row set unchanged.
HIGH_ZERO_FEATURES = [
    "Flow IAT Mean",
    "Flow IAT Std",
    "Idle Mean",
    "Idle Std",
]

# Threshold: rows with more than this fraction of zeros are dropped
ZERO_ROW_THRESHOLD = 0.5

# Node-level prediction targets. All seven are also present in
# NUMERICAL_FEATURES (i.e. usable as input features from a PAST window) -
# build_node_targets() in graph_builder.py aggregates them over a FUTURE
# window instead, exactly the same pattern previously used for "Flow Bytes/s"
# alone. This is the single source of truth for target columns; graph_builder.py,
# train_gnn.py, train_fused.py, and predict_fused.py all import it rather
# than hardcoding column names, so adding/removing a target only requires
# editing this list.
#
# "Flow Bytes/s" (throughput) is NO LONGER a prediction target - the model
# now predicts these seven flow-shape/timing features instead:
#   - "TotLen Fwd Pkts" / "TotLen Bwd Pkts" - total bytes carried per
#     direction (forward = originator->responder, backward = the reply
#     direction) - a per-direction volume signal, finer-grained than the
#     single aggregate "Flow Bytes/s" rate used previously.
#   - "Flow IAT Mean" - latency proxy (mean time between packets in the
#     flow - there's no true end-to-end delay available at this
#     flow-capture level, so inter-arrival time stands in for it).
#   - "Flow IAT Std"  - jitter proxy (RFC 3550 defines jitter as the
#     variation in packet spacing - this is exactly what inter-arrival-time
#     standard deviation measures).
#   - "Pkt Len Mean" / "Pkt Len Std" / "Pkt Len Var" - central tendency and
#     spread of packet size within the flow - a shape signal distinct from
#     both volume (TotLen) and timing (IAT); useful for telling e.g. bulky
#     eMBB-style traffic apart from small, frequent mMTC control messages.
#
# This dataset is flow-level (CICFlowMeter-style) capture, not per-packet
# RTT/one-way-delay measurement - there is no ground-truth "latency" or
# "jitter" field, hence the IAT-based proxies above. If a real latency/
# jitter column ever becomes available (e.g. from active probing rather
# than passive flow capture), swap it in here directly.
#
# All seven are heavily right-skewed (e.g. Flow IAT Std's mean is ~170x its
# median-adjacent min in this dataset) - see LOG1P_COLUMNS below, which
# compresses them (and Flow Bytes/s) the same way.
TARGET_COLUMNS = [
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Flow IAT Mean",   # latency proxy
    "Flow IAT Std",    # jitter proxy
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
]

# Columns that get log1p'd in preprocess_df (via apply_log1p_target) AND
# outlier-clipped (via clip_outliers) before scaling. This is DELIBERATELY
# a superset of TARGET_COLUMNS, not the same list: "Flow Bytes/s" is no
# longer a prediction target but MUST stay log1p'd regardless - both
# network_traffic_model.py's run_pipeline(already_log=True) and
# fusion.build_lstm_series() assume preprocess() has already log-transformed
# "Flow Bytes/s" (see their docstrings), and that assumption predates and is
# independent of whatever TARGET_COLUMNS currently is. Decoupling the two
# lists means a future change to TARGET_COLUMNS can't silently break the
# LSTM branch's log-space assumption again.
LOG1P_COLUMNS = ["Flow Bytes/s"] + [c for c in TARGET_COLUMNS if c != "Flow Bytes/s"]

CATEGORICAL_FEATURES = [
    "Protocol"
]

STRUCTURAL_COLUMNS = [
    "Source IP",
    "Destination IP"
]

# Kept through the pipeline for building time-based targets, but NOT fed
# to the model as an input feature (raw wall-clock time isn't stationary
# across a capture the way hour-of-day/day-of-week cyclical features are).
METADATA_COLUMNS = [
    "Timestamp",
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
    # Automatically detect separator: try ';' first, then ','. Or force ';'
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()

    if ";" in first_line and "," not in first_line:
        sep = ";"
    else:
        sep = ","
    
    return pd.read_csv(path, sep=sep)


# Timestamp formats seen in flow exports, tried in this order on whatever is
# still unparsed. iot_flows.csv mixes the first two: ISO for most days and
# CICFlowMeter's day-first 12-hour format for 2022-11-05/06 - 34,702 rows
# that were all dropped while only the format inferred from the first row was
# tried. Every format is explicit on purpose: dayfirst=True, or letting pandas
# guess per row, misreads the ISO rows as year-day-month.
TIMESTAMP_FORMATS = ["ISO8601", "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S"]


def parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse a Timestamp column that may mix TIMESTAMP_FORMATS - NaT where
    none matches. A column that is already datetime (e.g. read back from
    Influx) is returned unchanged."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    text = values.astype(str)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    for fmt in TIMESTAMP_FORMATS:
        todo = parsed.isna()
        if not todo.any():
            break
        parsed[todo] = pd.to_datetime(text[todo], format=fmt, errors="coerce")
    return parsed


# Data cleaning
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
    df.drop_duplicates(inplace=True)

    if "Timestamp" in df.columns:
        # Exports vary (and one CSV can mix formats) - see
        # TIMESTAMP_FORMATS. Rows matching none of them are dropped, since
        # the next-interval target construction requires every flow to
        # have a valid time.
        df["Timestamp"] = parse_timestamps(df["Timestamp"])
        n_before = len(df)
        df = df.dropna(subset=["Timestamp"])
        if len(df) < n_before:
            print(f"Dropped {n_before - len(df)} rows with unparseable Timestamp")
        # Flow order MUST match time order for build_next_interval_targets
        # (and for the LSTM's own flow-indexed lookback) to mean what it
        # says — CSV row order isn't guaranteed to already be chronological.
        df = df.sort_values("Timestamp").reset_index(drop=True)

    return df


# C: Row filtering — drop rows where too many features are zero
def filter_sparse_rows(df: pd.DataFrame,
                       threshold: float = ZERO_ROW_THRESHOLD) -> pd.DataFrame:
    """
    Remove rows where more than `threshold` fraction of
    HIGH_ZERO_FEATURES are zero. These rows carry little information.
    """
    df        = df.copy()
    cols      = [c for c in HIGH_ZERO_FEATURES if c in df.columns]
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


def clip_outliers(df: pd.DataFrame, col: str = "Flow Bytes/s",
                  upper_percentile: float = 99.9,
                  lower_percentile: float = None) -> pd.DataFrame:
    """
    Replace the IQR filter with a loose cap on extreme values.
    Keeps all rows, but clamps the column to the given percentiles.
    Default: cap at the 99.9th percentile (only the most extreme 0.1% are clipped).
    """
    df = df.copy()
    if upper_percentile is not None:
        hi = df[col].quantile(upper_percentile / 100.0)
        df[col] = df[col].clip(upper=hi)
    if lower_percentile is not None:
        lo = df[col].quantile(lower_percentile / 100.0)
        df[col] = df[col].clip(lower=lo)
    return df


import ipaddress

def aggregate_to_subnet(df: pd.DataFrame, prefix_length: int = 24) -> pd.DataFrame:
    df = df.copy()
    def to_subnet(ip: str) -> str:
        try:
            net = ipaddress.ip_network(f"{ip}/{prefix_length}", strict=False)
            return str(net.network_address)
        except Exception:
            return ip
    df["Source IP"]      = df["Source IP"].apply(to_subnet)
    df["Destination IP"] = df["Destination IP"].apply(to_subnet)
    return df


# Feature selection
def select_features(df: pd.DataFrame) -> pd.DataFrame:
    # Port columns are optional — included only if present in the dataset
    port_cols    = [c for c in PORT_COLUMNS if c in df.columns]
    meta_cols    = [c for c in METADATA_COLUMNS if c in df.columns]
    slice_cols   = [SLICE_COLUMN] if SLICE_COLUMN in df.columns else []
    columns      = (STRUCTURAL_COLUMNS + meta_cols + NUMERICAL_FEATURES + port_cols
                     + CATEGORICAL_FEATURES + slice_cols)
    missing_cols = [col for col in columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in dataset: {missing_cols}")
    return df[columns].copy()


def categorize_port(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replaces Source Port and Destination Port with categorical values:
        0 = well-known  (0-1023)
        1 = registered  (1024-49151)
        2 = dynamic     (49152-65535)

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
    df = pd.get_dummies(df, columns=["Protocol"], prefix="Protocol")
    return df


# Log1p transform
def apply_log1p_target(df: pd.DataFrame,
                       target_col: str | list[str] = "Flow Bytes/s") -> pd.DataFrame:
    """
    Apply log1p transformation to one or more target columns.
    Assumes values are non-negative (guaranteed by remove_negatives upstream).

    Accepts either a single column name (original behavior, still used by
    anything that only cares about one column) or a list of column names -
    preprocess_df/preprocess call this with LOG1P_COLUMNS (Flow Bytes/s +
    the 7 TARGET_COLUMNS) so every heavily right-skewed column gets the
    same heavy-tail compression Flow Bytes/s already got. This affects
    these columns' use as INPUT features too, not just as targets - same
    as how Flow Bytes/s has always been log1p'd on both sides, since
    there's only one preprocessed dataframe.

    graph_builder.inverse_target_scaler's apply_expm1=True call inverts
    whatever's in y (i.e. TARGET_COLUMNS, a subset of LOG1P_COLUMNS) -
    that's still correct as long as TARGET_COLUMNS stays a subset of
    LOG1P_COLUMNS (true by construction, see preprocessing.TARGET_COLUMNS/
    LOG1P_COLUMNS). "Flow Bytes/s" is log1p'd here too but is NOT part of
    y anymore, so nothing needs to invert it as a target - it only needs
    to stay log-scale for network_traffic_model.py / fusion.py's LSTM
    branch, which read it directly off this same preprocessed dataframe.
    """
    df = df.copy()
    cols = [target_col] if isinstance(target_col, str) else target_col
    for col in cols:
        df[col] = np.log1p(df[col])
    return df


# CICFlowMeter writes two column naming schemes: the short one of iot_flows.csv
# ("TotLen Fwd Pkts") and a long one ("Total Length of Fwd Packet", e.g. the
# 5G-CGAD dataset). The pipeline's names are the short ones, except for the
# four renamed in standardize_column_names.
LONG_CICFLOWMETER_NAMES = {
    "Total Fwd Packet": "Tot Fwd Pkts",
    "Total Bwd packets": "Tot Bwd Pkts",
    "Total Length of Fwd Packet": "TotLen Fwd Pkts",
    "Total Length of Bwd Packet": "TotLen Bwd Pkts",
    "Fwd Packet Length Max": "Fwd Pkt Len Max",
    "Fwd Packet Length Min": "Fwd Pkt Len Min",
    "Fwd Packet Length Mean": "Fwd Pkt Len Mean",
    "Fwd Packet Length Std": "Fwd Pkt Len Std",
    "Bwd Packet Length Max": "Bwd Pkt Len Max",
    "Bwd Packet Length Min": "Bwd Pkt Len Min",
    "Bwd Packet Length Mean": "Bwd Pkt Len Mean",
    "Bwd Packet Length Std": "Bwd Pkt Len Std",
    "Fwd IAT Total": "Fwd IAT Tot",
    "Bwd IAT Total": "Bwd IAT Tot",
    "Fwd Header Length": "Fwd Header Len",
    "Bwd Header Length": "Bwd Header Len",
    "Fwd Packets/s": "Fwd Pkts/s",
    "Bwd Packets/s": "Bwd Pkts/s",
    "Packet Length Min": "Pkt Len Min",
    "Packet Length Max": "Pkt Len Max",
    "Packet Length Mean": "Pkt Len Mean",
    "Packet Length Std": "Pkt Len Std",
    "Packet Length Variance": "Pkt Len Var",
    "FIN Flag Count": "FIN Flag Cnt",
    "SYN Flag Count": "SYN Flag Cnt",
    "RST Flag Count": "RST Flag Cnt",
    "PSH Flag Count": "PSH Flag Cnt",
    "ACK Flag Count": "ACK Flag Cnt",
    "URG Flag Count": "URG Flag Cnt",
    "CWR Flag Count": "CWE Flag Count",  # sic: the short scheme's own spelling
    "ECE Flag Count": "ECE Flag Cnt",
    "Average Packet Size": "Pkt Size Avg",
    "Fwd Segment Size Avg": "Fwd Seg Size Avg",
    "Bwd Segment Size Avg": "Bwd Seg Size Avg",
    "Fwd Bytes/Bulk Avg": "Fwd Byts/b Avg",
    "Fwd Packet/Bulk Avg": "Fwd Pkts/b Avg",
    "Fwd Bulk Rate Avg": "Fwd Blk Rate Avg",
    "Bwd Bytes/Bulk Avg": "Bwd Byts/b Avg",
    "Bwd Packet/Bulk Avg": "Bwd Pkts/b Avg",
    "Bwd Bulk Rate Avg": "Bwd Blk Rate Avg",
    "Subflow Fwd Packets": "Subflow Fwd Pkts",
    "Subflow Fwd Bytes": "Subflow Fwd Byts",
    "Subflow Bwd Packets": "Subflow Bwd Pkts",
    "Subflow Bwd Bytes": "Subflow Bwd Byts",
    "FWD Init Win Bytes": "Init Fwd Win Byts",
    "Bwd Init Win Bytes": "Init Bwd Win Byts",
}


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename common variations to the expected canonical names.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    rename_map = {
        **LONG_CICFLOWMETER_NAMES,
        "Flow Byts/s": "Flow Bytes/s",
        "Flow Pkts/s": "Flow Packets/s",
        "Src IP":      "Source IP",
        "Dst IP":      "Destination IP",
        "Src Port":    "Source Port",
        "Dst Port":    "Destination Port",
    }
    df.rename(columns=rename_map, inplace=True)
    return df


# =========================
# PREPROCESSING PIPELINE
# =========================
def preprocess_df(df: pd.DataFrame,
                  filter_outliers: bool = True,
                  subnet_aggregation: bool = False,
                  subnet_prefix: int = 24,
                  fill_missing_features: bool = False,
                  include_slice_label: bool = False) -> pd.DataFrame:
    """
    Same pipeline as preprocess(), but starting from an already-loaded
    DataFrame instead of a CSV path. Use this when the source is
    InfluxDB (see influx_reader.fetch_flows()) or any other in-memory
    source — anything that already has the raw column names EngineFlow.py
    / a CSV would produce (Src IP, Dst IP, Protocol, Flow Duration, ...).

    Args:
        df                    : Raw flow DataFrame (pre-standardization).
        filter_outliers       : Remove negatives and IQR outliers (default: True).
        subnet_aggregation    : Aggregate IPs to subnet level (default: False).
        subnet_prefix         : Subnet mask bits — 16=/16, 24=/24 (default: 24).
        fill_missing_features : If True, fill any missing NUMERICAL_FEATURES
                                columns with 0.0 instead of raising an error.
        include_slice_label   : If True, derive a URLLC/eMBB/mMTC "Slice"
                                column via slice_labeling.label_slices()
                                (hybrid device-label + clustering — see
                                slice_labeling.py) and carry it through
                                select_features(). Training-time only: it
                                keys off the dataset's device/app "Label"
                                column, which doesn't exist on live/
                                unlabeled traffic, so label_slices() no-ops
                                gracefully if that column is missing rather
                                than raising — safe to leave True even for
                                a pipeline that sometimes runs on live data.
                                Default False so nothing about the existing
                                two callers (train_gnn.py's non-fused path,
                                predict_fused.py's inference path) changes
                                unless they explicitly opt in.
    """
    df = standardize_column_names(df)

    if fill_missing_features:
        for col in NUMERICAL_FEATURES:
            if col not in df.columns:
                df[col] = 0.0

    df = clean_data(df)

    if filter_outliers:
        df = remove_negatives(df)
        # Clip every log1p-bound column (Flow Bytes/s + the 7 new targets),
        # not just Flow Bytes/s - all of them are heavily right-skewed (see
        # TARGET_COLUMNS docstring above), so leaving the new ones unclipped
        # would let a handful of extreme flows dominate their StandardScaler
        # fit in graph_builder.fit_target_scaler. 99.0 (vs. the original
        # 95.0 used for Flow Bytes/s alone) is intentionally less aggressive
        # now that it's applied across seven additional columns at once -
        # clipping each one at 95% would compound into a much larger total
        # fraction of rows touched somewhere.
        for col in LOG1P_COLUMNS:
            if col in df.columns:
                df = clip_outliers(df, col=col, upper_percentile=99.0)

    if subnet_aggregation:
        df = aggregate_to_subnet(df, prefix_length=subnet_prefix)

    # Must run BEFORE select_features() narrows the column set — the
    # clustering fallback in label_slices() needs packet-length/flag/
    # window columns that select_features() would otherwise strip.
    #
    # If a Slice column is ALREADY present at this point (e.g. Influx data
    # read back with EngineFlow.py's "slice" tag already resolved to a
    # column - see EngineFlow.py section 1b / gnn_config.get_dataframe()),
    # trust it as-is rather than re-deriving via label_slices(). That
    # value is the real slice each row's Source IP was assigned from the
    # CSV it was generated from - re-running label_slices() on it would
    # instead try to treat it as a device-label string to keyword-match/
    # cluster, discarding a known-good value for a re-derived guess.
    # CSV data has no such pre-existing Slice column, so this doesn't
    # change that path at all.
    if include_slice_label:
        if SLICE_COLUMN in df.columns:
            print(f"[preprocessing] '{SLICE_COLUMN}' column already present "
                  f"- using it as-is, skipping label_slices() re-derivation.")
        else:
            df, _, _ = label_slices(df)

    df = filter_sparse_rows(df)
    df = impute_zeros(df)
    df = select_features(df)
    df = categorize_port(df)
    df = encode_protocol(df)
    df = apply_log1p_target(df, target_col=LOG1P_COLUMNS)

    return df


def preprocess(path: str,
               filter_outliers: bool = True,
               subnet_aggregation: bool = False,
               subnet_prefix: int = 24,
               fill_missing_features: bool = False,
               include_slice_label: bool = False) -> pd.DataFrame:
    """
    Full preprocessing pipeline starting from a CSV path:
        load -> standardize column names -> clean -> outlier filtering (optional)
        -> subnet aggregation (optional) -> slice labeling (optional) ->
        sparse row filtering -> zero imputation -> feature selection ->
        port categorization -> protocol encoding -> log1p target transform

    Args:
        path                  : Path to CSV file.
        filter_outliers       : Remove negatives and IQR outliers (default: True).
        subnet_aggregation    : Aggregate IPs to subnet level (default: False).
        subnet_prefix         : Subnet mask bits — 16=/16, 24=/24 (default: 24).
        fill_missing_features : If True, fill any missing NUMERICAL_FEATURES
                                columns with 0.0 instead of raising an error.
                                Useful when testing with partial datasets.
        include_slice_label   : See preprocess_df's docstring.
    """
    df = load_data(path)
    return preprocess_df(
        df,
        filter_outliers=filter_outliers,
        subnet_aggregation=subnet_aggregation,
        subnet_prefix=subnet_prefix,
        fill_missing_features=fill_missing_features,
        include_slice_label=include_slice_label,
    )


# =========================
# DEBUG / STANDALONE RUN
# =========================
if __name__ == "__main__":
    from gnn_config import validate
    path = validate()

    df = preprocess(path)

    print("Preprocessing done.")
    print("Shape:", df.shape)
    print(f"Unique Source IPs:      {df['Source IP'].nunique()}")
    print(f"Unique Destination IPs: {df['Destination IP'].nunique()}")
    print(f"Total unique nodes:     "
          f"{pd.concat([df['Source IP'], df['Destination IP']]).nunique()}")
    print(df.head())