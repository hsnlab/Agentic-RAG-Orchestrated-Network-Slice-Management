"""
slice_labeling.py
==================
Derives a 2-class network-slice label (URLLC / eMBB) for each flow,
so it can be trained as an auxiliary classification target alongside the
existing throughput/latency/jitter regression targets (see
preprocessing.TARGET_COLUMNS) and handed to the RAG orchestrator alongside
the numeric predictions.

There is no ground-truth slice label in the raw dataset - "Slice" doesn't
exist as a 5G concept at the flow-capture level. This module builds one,
using two signals combined (Option D from the original discussion):

  1. DEVICE-LABEL MAPPING (primary signal). The dataset's `Label` column
     is a device/application type (e.g. "Smart_Camera", "Door_Lock",
     "Temp_Sensor" - exact strings depend on your capture). Each distinct
     device/app label is matched against DEVICE_KEYWORDS below to decide
     which slice its traffic represents. This is the strongest signal
     available: it reflects what the device actually IS, not just how its
     traffic happens to look in one capture.

  2. CLUSTERING FALLBACK (for device labels the keyword matcher can't
     place). Unrecognized device types are grouped by their AGGREGATE
     traffic profile (throughput, IAT, packet size, window size, flag
     counts - a richer feature set than the 3 regression targets alone)
     and clustered into 2 groups with k-means. Each cluster is then mapped
     to whichever slice its centroid's throughput/latency/jitter profile
     best matches (3GPP-style: eMBB = highest throughput, URLLC = lowest
     latency+jitter ).

Clustering/keyword-matching happens ONCE PER DEVICE TYPE, not per flow -
a device's traffic profile is aggregated first, then the whole device type
gets one slice assignment, applied to every flow of that device. This is
both more robust (averages out per-flow noise) and more physically
sensible (a given IoT device's role doesn't change flow-to-flow).

IMPORTANT: `Label` is only used to CONSTRUCT the training target - it is
never fed to the model as an input feature (see preprocessing.select_features,
which does not include it). At inference time on live/unlabeled traffic
there is no `Label` column at all, and the model doesn't need one - it
predicts slice from the same node/edge features it already computes.
label_slices() is a training-time-only step; if `Label` isn't present
(e.g. accidentally called on live Influx flows), it skips gracefully
rather than raising, so it's safe to leave wired into the shared
preprocessing pipeline.

WORKFLOW FOR YOU
-----------------
1. Run `python slice_labeling.py` once against your configured dataset
   (gnn_config.DATA_SOURCE). It prints every distinct device label, which
   slice it landed in, why (keyword match vs. cluster fallback), and the
   traffic profile that drove the decision.
2. Skim that table. If anything looks wrong (a device keyword-matched to
   the wrong slice, or a cluster-fallback assignment looks off), add an
   entry to MANUAL_OVERRIDES below - it takes priority over both the
   keyword matcher and the clustering fallback.
3. Re-run to confirm. Once you're happy with it, preprocessing.py picks
   this up automatically via preprocess_df(..., include_slice_label=True).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =========================
# CONSTANTS
# =========================
SLICE_COLUMN = "Slice"          # column name added to the dataframe
DEVICE_LABEL_COLUMN = "Label"   # raw dataset column this is derived from

SLICE_CLASSES = ["URLLC", "eMBB"]

SLICE_TO_IDX = {name: i for i, name in enumerate(SLICE_CLASSES)}
IDX_TO_SLICE = {i: name for name, i in SLICE_TO_IDX.items()}

# Richer feature set than the 3 regression targets - used only for the
# clustering fallback (device labels the keyword matcher can't place).
# All names are the ORIGINAL CICFlowMeter/dataset column names, present
# before preprocessing.select_features() narrows the column set - this
# function MUST run before that narrowing (see preprocessing.py wiring).
RICH_FEATURE_COLS = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std",
    "Fwd Pkt Len Mean", "Fwd Pkt Len Std",
    "Bwd Pkt Len Mean", "Bwd Pkt Len Std",
    "Pkt Size Avg", "Down/Up Ratio",
    "Init Fwd Win Byts", "Init Bwd Win Byts",
    "Active Mean", "Idle Mean",
    "SYN Flag Cnt", "ACK Flag Cnt", "PSH Flag Cnt",
]

# Keyword matcher over device/app label strings. Checked in this priority
# order (URLLC first) so an ambiguous name containing e.g. both "camera"
# and "alarm" resolves toward the safety-critical interpretation. THESE
# ARE A STARTING POINT, not a verified mapping for your specific dataset -
# see MANUAL_OVERRIDES below and the WORKFLOW note at the top of the file.
DEVICE_KEYWORDS = {
    "URLLC": [
        "lock", "alarm", "panic", "actuator", "valve",
        "brake", "emergency", "robot", "drone",
        "safety", "control", "plc",
    ],

    "eMBB": [
        "camera", "cam", "video", "stream",
        "tv", "media", "voip", "audio", "speaker",
    ],
}

# Fill this in after reviewing explain_slice_assignment()'s printed table -
# e.g. MANUAL_OVERRIDES = {"Smart_Camera_1": "eMBB", "Door_Lock_A": "URLLC"}.
# Keys must match the raw values in the DEVICE_LABEL_COLUMN exactly.
MANUAL_OVERRIDES: dict[str, str] = {}

def _rank(value: float, reference: pd.Series) -> float:
    """Return percentile rank in [0, 1]."""
    return float((reference <= value).mean())

def _match_device_keyword(label: str) -> str | None:
    lower = str(label).lower()
    for slice_name in SLICE_CLASSES:
        for kw in DEVICE_KEYWORDS[slice_name]:
            if kw in lower:
                return slice_name
    return None


def _slice_thresholds(df: pd.DataFrame) -> dict[str, float]:
    """
    Dataset-wide (all rows, not just unresolved devices) percentile cutoffs
    used to classify cluster centroids by ABSOLUTE traffic profile rather
    than by ranking centroids against each other. Ranking-only breaks down
    when there are fewer than 3 unresolved device types to compare (e.g.
    exactly 1 unresolved device would always get labeled eMBB by a pure
    "argmax throughput" rule, regardless of its actual value) - anchoring
    to the full dataset's distribution avoids that.
    """
    thresholds = {"throughput_hi": float("inf"), "latency_jitter_lo": float("-inf")}
    if "Flow Bytes/s" in df.columns:
        thresholds["throughput_hi"] = df["Flow Bytes/s"].quantile(0.66)
    if "Flow IAT Mean" in df.columns and "Flow IAT Std" in df.columns:
        lat_jit = df["Flow IAT Mean"] + df["Flow IAT Std"]
        thresholds["latency_jitter_lo"] = lat_jit.quantile(0.33)
    return thresholds


def _map_centroids_to_slices(
    centroids: np.ndarray, feature_cols: list[str], thresholds: dict[str, float]
) -> dict[int, str]:
    """
    Assigns each cluster centroid (row of `centroids`, in `feature_cols`
    order, ORIGINAL units - already inverse-transformed from the
    clustering scaler) to a slice using absolute, dataset-wide thresholds
    (see _slice_thresholds):
      - 2+ clusters : RANKED against each other, not against fixed
                       population-wide cutoffs independently:
                         1. lowest latency+jitter -> URLLC (checked first -
                            tight, consistent timing is URLLC's specific,
                            defining trait; a cluster having decent
                            throughput too shouldn't disqualify it)
                         2. highest throughput among what's left -> eMBB
                       This guarantees every cluster gets a DIFFERENT
                       slice (up to 3 clusters) - the earlier absolute-
                       threshold version tested each cluster against a
                       fixed percentile independently, which let two
                       clusters both clear the same bar and collapse to
                       the same label (first all-eMBB, then after
                       reordering all-URLLC - reordering alone doesn't
                       fix a shared, unbounded threshold).
      - exactly 1 cluster : nothing to rank against, so this falls back to
                       the absolute, dataset-wide percentile thresholds
                       from _slice_thresholds instead (see
                       _classify_by_absolute_threshold below).
    """
    idx = {name: feature_cols.index(name) for name in
           ("Flow Bytes/s", "Flow IAT Mean", "Flow IAT Std") if name in feature_cols}
    n = centroids.shape[0]

    if n <= 1:
        return _classify_by_absolute_threshold(centroids, idx, thresholds)

    if n == 2:
        assignment = {}
        throughput = centroids[:, idx["Flow Bytes/s"]]
        iat_jitter = (
            centroids[:, idx["Flow IAT Mean"]]
            + centroids[:, idx["Flow IAT Std"]]
        )

        # A két klaszter között normalizálunk.
        t_min, t_max = throughput.min(), throughput.max()
        j_min, j_max = iat_jitter.min(), iat_jitter.max()

        t_norm = (
            (throughput - t_min) / (t_max - t_min)
            if t_max > t_min
            else np.zeros(2)
        )

        j_norm = (
            (iat_jitter - j_min) / (j_max - j_min)
            if j_max > j_min
            else np.zeros(2)
        )

        # eMBB: elsősorban magas throughput
        # URLLC: elsősorban alacsony latency + jitter
        embb_score = (
            0.7 * t_norm
            + 0.3 * (1.0 - j_norm)
        )
        
        embb_cluster = int(np.argmax(embb_score))
        urllc_cluster = 1 - embb_cluster

        assignment[embb_cluster] = "eMBB"
        assignment[urllc_cluster] = "URLLC"

    return assignment

def _classify_traffic_profile(
    throughput: float,
    iat_mean: float,
    iat_std: float,
    reference_df: pd.DataFrame,
) -> str:

    urllc_score, embb_score = _traffic_slice_scores(
        throughput,
        iat_mean,
        iat_std,
        reference_df,
    )

    return "URLLC" if urllc_score >= embb_score else "eMBB"


def _classify_by_absolute_threshold(
    centroids: np.ndarray, idx: dict[str, int], thresholds: dict[str, float]
) -> dict[int, str]:
    """Fallback for the single-cluster case (see _map_centroids_to_slices) -
    nothing to rank against, so each cluster is tested independently
    against the dataset-wide percentile cutoffs from _slice_thresholds."""
    assignment: dict[int, str] = {}
    for i in range(centroids.shape[0]):
        thpt = centroids[i, idx["Flow Bytes/s"]] if "Flow Bytes/s" in idx else None
        if "Flow IAT Mean" in idx and "Flow IAT Std" in idx:
            lat_jit = centroids[i, idx["Flow IAT Mean"]] + centroids[i, idx["Flow IAT Std"]]
        else:
            lat_jit = None

        if lat_jit is not None and lat_jit <= thresholds["latency_jitter_lo"]:
            assignment[i] = "URLLC"
        elif thpt is not None and thpt >= thresholds["throughput_hi"]:
            assignment[i] = "eMBB"
        else:
            assignment[i] = "eMBB"

    return assignment


def _cluster_and_classify(
    df: pd.DataFrame, cols: list[str], thresholds: dict[str, float],
    random_state: int = 42, k: int | None = None,
) -> tuple[np.ndarray, dict[int, str], pd.DataFrame]:
    """
    Fits KMeans(k) on `df[cols]` (standardized), then classifies each
    resulting cluster by the MEDIAN of its members' RAW (unstandardized)
    feature values - not the KMeans centroid (a MEAN in scaled space,
    inverse-transformed). Medians are far more robust to the heavy right
    skew common in traffic features (Flow Bytes/s, IAT) - a handful of
    very large flows can drag a cluster's mean well above where most of
    its actual members sit, which previously caused every cluster to
    clear the eMBB throughput threshold regardless of typical behavior.
    Comparing a median against a *quantile* threshold (see
    _slice_thresholds) keeps the comparison apples-to-apples: both are
    rank-based, neither is mean-based.

    k defaults to min(2, len(df)) - fewer rows than 3 (e.g. clustering
    device-level profiles when only 1-2 devices are unresolved) still
    produces a sensible result rather than erroring.

    Returns (cluster_ids, cluster_to_slice, cluster_stats) where
    cluster_stats is indexed by cluster id with columns = cols +
    [assigned_slice, n_members] - suitable to hand straight to
    explain_slice_assignment (n_members renamed to n_flows by callers).
    """
    if k is None:
        k = min(2, len(df))

    scaler = StandardScaler()
    X = scaler.fit_transform(df[cols].values)

    if k >= 2:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
        cluster_ids = km.labels_
    else:
        cluster_ids = np.zeros(len(df), dtype=int)

    medians = np.vstack([
        df.loc[cluster_ids == i, cols].median().values for i in range(k)
    ])
    cluster_to_slice = _map_centroids_to_slices(medians, cols, thresholds)

    stats = pd.DataFrame(medians, columns=cols)
    stats["assigned_slice"] = [cluster_to_slice[i] for i in range(k)]
    stats["n_members"] = [int((cluster_ids == i).sum()) for i in range(k)]
    stats.index.name = "cluster"

    return cluster_ids, cluster_to_slice, stats


def _label_slices_by_flow_clustering(
    df: pd.DataFrame, cols: list[str], random_state: int = 42, n_clusters: int = 2,
) -> tuple[pd.Series, dict[int, str], pd.DataFrame]:
    """
    Clusters INDIVIDUAL FLOWS directly on their traffic profile (RICH_FEATURE_COLS),
    ignoring the device_label_col entirely. Used when that column doesn't carry
    enough distinct values to group by (see label_slices' insufficient_diversity
    check) - e.g. an intrusion-detection dataset where Label is attack-type/
    benign, not device identity, so every legitimate flow shares one value and
    per-device aggregation collapses to a single point with no variance for
    clustering to work with. This is real per-flow Option B: each flow's own
    packet-length/timing/window profile decides its cluster, so genuinely
    different device behaviors (a camera vs. a sensor) still separate even
    though the dataset never names which device produced which flow.
    """
    thresholds = _slice_thresholds(df)
    cluster_ids, cluster_to_slice, stats = _cluster_and_classify(
        df, cols, thresholds, random_state=random_state, k=n_clusters,
    )
    slice_series = pd.Series(cluster_to_slice[c] for c in cluster_ids)
    slice_series.index = df.index

    diag = stats.rename(columns={"n_members": "n_flows"})
    diag["method"] = "flow-level cluster fallback (Label lacks device diversity)"

    return slice_series, cluster_to_slice, diag


def label_slices(
    df: pd.DataFrame,
    device_label_col: str = DEVICE_LABEL_COLUMN,
    feature_cols: list[str] | None = None,
    random_state: int = 42,
    min_device_labels: int = 3,
    max_dominant_share: float = 0.9,
) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    """
    Adds a SLICE_COLUMN ("Slice") column to `df`, one of SLICE_CLASSES per
    row, derived per-device-type where possible (see module docstring), with
    an automatic fallback to per-FLOW clustering when device_label_col
    doesn't carry enough distinct values to group by in the first place -
    e.g. an intrusion-detection dataset where every benign flow shares one
    Label value like "No Label" or "Benign", and the real device-type
    information (camera vs. sensor vs. bulb) was simply never captured in
    that column. Grouping by a single value collapses all traffic-profile
    variance to one point, which any clustering method - not just this one -
    can't do anything useful with; falling back to clustering individual
    flows directly recovers the same underlying signal (devices really do
    have distinct traffic *behavior*, whether or not the CSV names them).

    Returns (df_with_slice_column, mapping, diagnostic_profile). In the
    normal per-device path, `mapping` is {device_label: slice} and
    `diagnostic_profile` is indexed by device label (as before). In the
    flow-clustering fallback path, `mapping` is {cluster_id: slice} and
    `diagnostic_profile` is indexed by cluster - explain_slice_assignment()
    handles both shapes, since both have assigned_slice/method/n_flows
    columns.

    min_device_labels / max_dominant_share control when the fallback
    triggers: fewer than `min_device_labels` distinct device values, OR
    one device value covering more than `max_dominant_share` of all flows,
    is treated as "not enough diversity to group by" and triggers the
    flow-level fallback instead.

    If `device_label_col` isn't present in `df` at all (e.g. called on
    live, unlabeled traffic), returns df unchanged - no "Slice" column
    added - rather than raising, so this is safe to leave wired into a
    shared pipeline that also runs against live data.
    """
    if device_label_col not in df.columns:
        print(f"[slice_labeling] '{device_label_col}' column not found - "
              f"skipping slice labeling (expected for live/unlabeled traffic).")
        return df, {}, pd.DataFrame()

    df = df.copy()
    cols = [c for c in (feature_cols or RICH_FEATURE_COLS) if c in df.columns]
    missing = [c for c in (feature_cols or RICH_FEATURE_COLS) if c not in df.columns]
    if missing:
        print(f"[slice_labeling] {len(missing)} rich feature columns not in df "
              f"(clustering will use the remaining {len(cols)}): {missing}")
    if not cols:
        print(f"[slice_labeling] None of the rich feature columns are present - "
              f"cannot label slices at all. Returning df unchanged.")
        return df, {}, pd.DataFrame()

    device_counts = df.groupby(device_label_col).size()
    dominant_share = device_counts.max() / device_counts.sum() if len(device_counts) else 1.0
    insufficient_diversity = (len(device_counts) < min_device_labels) or (dominant_share > max_dominant_share)

    if insufficient_diversity:
        print(f"[slice_labeling] '{device_label_col}' has only {len(device_counts)} "
              f"distinct value(s), dominant one covers "
              f"{dominant_share:.1%} of flows - not enough diversity to group "
              f"by device (common for intrusion-detection datasets, where this "
              f"column is attack-type/benign rather than device identity). "
              f"Falling back to per-FLOW clustering on traffic profile instead "
              f"- see _label_slices_by_flow_clustering.")
        slice_series, mapping, diag = _label_slices_by_flow_clustering(df, cols, random_state)
        df[SLICE_COLUMN] = slice_series
        return df, mapping, diag

    device_groups = df.groupby(device_label_col)
    device_profile = device_groups[cols].mean()
    device_counts = device_groups.size()

    device_to_slice: dict[str, str] = {}
    method: dict[str, str] = {}
    unresolved = []

    for device in device_counts.index:
        device_str = str(device)
        if device_str in MANUAL_OVERRIDES:
            device_to_slice[device] = MANUAL_OVERRIDES[device_str]
            method[device] = "manual override"
            continue
        kw_match = _match_device_keyword(device_str)
        if kw_match is not None:
            device_to_slice[device] = kw_match
            method[device] = "keyword match"
        else:
            unresolved.append(device)

    if unresolved and cols:
        prof = device_profile.loc[unresolved]
        thresholds = _slice_thresholds(df)
        cluster_ids, cluster_to_slice_by_id, _ = _cluster_and_classify(
            prof.reset_index(drop=True), cols, thresholds, random_state=random_state,
        )
        for device, cid in zip(unresolved, cluster_ids):
            device_to_slice[device] = cluster_to_slice_by_id[cid]
            method[device] = f"cluster fallback (cluster {cid})"
    elif unresolved:
        # No usable feature columns at all - can't cluster. Leave unresolved
        # devices as "Unknown" rather than guessing.
        for device in unresolved:
            device_to_slice[device] = "Unknown"
            method[device] = "unresolved (no features available)"

    slice_series = df[device_label_col].map(device_to_slice)
    df[SLICE_COLUMN] = slice_series.fillna("Unknown")

    device_profile = device_profile.copy()
    device_profile["assigned_slice"] = pd.Series(device_to_slice)
    device_profile["method"] = pd.Series(method)
    device_profile["n_flows"] = device_counts

    return df, device_to_slice, device_profile


def build_ip_slice_map(
    df: pd.DataFrame,
    ip_col: str = "Source IP",
    **label_slices_kwargs,
) -> dict[str, str]:
    """
    Runs label_slices() on `df` (whatever path it takes - device-keyword
    match or the per-flow clustering fallback; see label_slices()'s
    docstring for when each applies) and collapses the result to one
    slice per Source IP, via the mode of that IP's per-flow Slice values -
    the exact same "mode of Slice, grouped by Source IP" aggregation
    graph_builder.build_node_slice_targets() already does per training
    window, just computed once, globally, across the whole dataframe.

    This exists so a slice label can be attached to something an IP
    ADDRESS carries - not a device-label string - which is what makes it
    usable by EngineFlow.py: that generator already samples each
    synthetic flow from a per-Source-IP latent centroid learned from this
    same real CSV (see EngineFlow.py's IP_CENTROIDS_T), so a generated
    flow for a given Src IP is the synthetic twin of that real IP's
    traffic. Tagging generated flows with THIS mapping, keyed by the same
    src_ip, gives synthetic data a slice label with the same provenance
    and quality as the real CSV's - not a separate, lower-signal fallback
    computed on synthetic data directly.

    Returns {ip: slice_name}. IPs with no resolvable slice (e.g. every
    flow for that IP fell into "Unknown") are omitted rather than mapped
    to a placeholder - callers should decide their own fallback for a
    missing key (e.g. "Unknown"), since what's appropriate differs by
    caller (a training pipeline may want to drop the row; a live tagger
    may want a safe default label).
    """
    labeled_df, _, _ = label_slices(df, **label_slices_kwargs)
    if SLICE_COLUMN not in labeled_df.columns or ip_col not in labeled_df.columns:
        return {}

    def _mode(s: pd.Series):
        vc = s[s != "Unknown"].value_counts()
        return vc.idxmax() if len(vc) else None

    modes = labeled_df.groupby(ip_col)[SLICE_COLUMN].agg(_mode)
    return {ip: slice_name for ip, slice_name in modes.items() if slice_name is not None}


def explain_slice_assignment(device_profile: pd.DataFrame) -> None:
    """Pretty-prints label_slices()'s device_profile for manual review."""
    if device_profile.empty:
        print("[slice_labeling] Nothing to show (no device labels found).")
        return
    display_cols = ["assigned_slice", "method", "n_flows"] + [
        c for c in ("Flow Bytes/s", "Flow IAT Mean", "Flow IAT Std", "Pkt Size Avg")
        if c in device_profile.columns
    ]
    pd.set_option("display.max_rows", None)
    pd.set_option("display.width", 160)
    print("\n=== Device label -> slice assignment ===")
    print(device_profile[display_cols].sort_values("assigned_slice").to_string())
    print("\nIf any row looks wrong, add it to MANUAL_OVERRIDES in "
          "slice_labeling.py (key = exact Label value) and re-run.")
    print("\nSlice distribution (by flow count):")
    print(device_profile.groupby("assigned_slice")["n_flows"].sum().to_string())

def _traffic_slice_scores(
    throughput: float,
    iat_mean: float,
    iat_std: float,
    reference_df: pd.DataFrame,
) -> tuple[float, float]:

    throughput_rank = _rank(
        throughput,
        reference_df["Flow Bytes/s"]
    )

    iat_rank = _rank(
        iat_mean,
        reference_df["Flow IAT Mean"]
    )

    jitter_rank = _rank(
        iat_std,
        reference_df["Flow IAT Std"]
    )

    urllc_score = (
        0.50 * (1.0 - iat_rank)
        + 0.35 * (1.0 - jitter_rank)
        + 0.15 * (1.0 - throughput_rank)
    )

    embb_score = (
        0.75 * throughput_rank
        + 0.15 * iat_rank
        + 0.10 * jitter_rank
    )

    return urllc_score, embb_score

if __name__ == "__main__":
    import json
    import gnn_config
    from preprocessing import standardize_column_names, clean_data, remove_negatives, clip_outliers

    df = gnn_config.get_dataframe()
    df = standardize_column_names(df)
    df = clean_data(df)
    # Mirrors preprocess_df's default filter_outliers=True path - label_slices()
    # runs AFTER this step in the real pipeline, so previewing it here (rather
    # than on raw, outlier-laden data) is what actually gets clustered during
    # training. Skipping this step previously made the standalone preview
    # meaningless: it saw a very different value distribution than training does.
    df = remove_negatives(df)
    df = clip_outliers(df, col="Flow Bytes/s", upper_percentile=99.0)

    _, _, profile = label_slices(df)
    explain_slice_assignment(profile)

    # This run's df is whatever gnn_config.DATA_SOURCE currently points at -
    # for the map EngineFlow.py consumes to be meaningful, this MUST be the
    # real CSV (the map is keyed by the real Source IPs EngineFlow.py's
    # IP_CENTROIDS_T was fit on; running this against "influx" would produce
    # a map keyed by whatever IPs happened to be live in that Influx window,
    # which is not what EngineFlow.py's generation loop needs).
    if gnn_config.DATA_SOURCE != "csv":
        print(
            f"\n[slice_labeling] Skipping ip_slice_map.json: DATA_SOURCE is "
            f"{gnn_config.DATA_SOURCE!r}, not 'csv'. Switch DATA_SOURCE to "
            f"'csv' and re-run this script (only this standalone script, "
            f"not your training/inference DATA_SOURCE) to (re)generate the "
            f"map EngineFlow.py reads."
        )
    else:
        ip_map = build_ip_slice_map(df)
        map_path = gnn_config.DATA_DIR / "ip_slice_map.json"
        with open(map_path, "w") as f:
            json.dump(ip_map, f, indent=2, sort_keys=True)
        print(f"\n[slice_labeling] Wrote {len(ip_map)} Source IP -> Slice "
              f"entries to {map_path}")
        print("Re-run this script any time iot_flows.csv changes, so "
              "EngineFlow.py's map stays in sync with what it's actually "
              "generating from.")