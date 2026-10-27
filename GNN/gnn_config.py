"""
GNN Pipeline Configuration

Edit ACTIVE_CSV to switch between CSV datasets, or set DATA_SOURCE to
"influx" to pull live synthetic flows from InfluxDB instead.
All scripts (preprocessing, features, baseline, graph_builder, train_gnn)
read from this file automatically.
"""

from pathlib import Path

from slice_labeling import SLICE_COLUMN

# ============================================================
# EDIT THESE LINES TO SWITCH DATASET / SOURCE
# ============================================================
DATA_SOURCE = "csv"          # "csv" or "influx"
ACTIVE_CSV = "iot_flows.csv"  # only used when DATA_SOURCE == "csv"

# only used when DATA_SOURCE == "influx" — fetched by COUNT, not by time
# window, since the model needs an exact number of flows (window_size,
# 750 by default in train_fused.py/predict_fused.py) rather than
# "however many happened to land in the last N minutes".
INFLUX_FLOW_COUNT = 1000000
INFLUX_LOOKBACK_HOURS = 288     # outer time bound so the count query
                                # doesn't have to scan the whole bucket

# EngineFlow.py names a new measurement per run (flow_YYYY_MM_DD_HH_MM).
# Leave this as None to pool flows across every run that's ever written
# to the bucket - fine for a quick look at the data, but WRONG for
# training: a 750-flow window that straddles two separate runs mixes
# unrelated traffic into one "window", corrupting IAT/active/idle stats
# near the boundary. Set this to one exact measurement name to pin
# training to a single run instead - run
# `python -c "from influx_reader import list_measurements as l; print(l())"`
# to see what's available.
ACTIVE_MEASUREMENT = "generated_flows_2026-08-14_10-20"  # None or exact measurement name (python -c "from influx_reader import list_measurements as l; print(l())")
# ============================================================

# Resolved absolute path — do not edit
#DATA_DIR  = Path(__file__).parent / "data_csv"
DATA_DIR = Path(__file__).parent.parent / "Engine"   # go up to root, then into engine
ACTIVE_CSV = "generated_flows_2026-08-27_12-04.csv"  # only used when DATA_SOURCE == "csv"
DATA_PATH = DATA_DIR / ACTIVE_CSV

# Where every script in this folder (network_traffic_model.py, train_gnn.py,
# train_fused.py, predict_fused.py) writes checkpoints/plots/predictions by
# default - anchored to THIS file's own directory (gnn/outputs), not the
# caller's current working directory, so it doesn't matter whether a script
# is run as `python gnn/train_gnn.py` from the repo root or `python
# train_gnn.py` from inside gnn/ - both land in the same gnn/outputs.
OUTPUT_DIR = Path(__file__).parent / "outputs"

# Placeholder device/app label used for sources that don't carry real
# device identity - currently BOTH the CSV (whose real "Label" column is
# uniformly "No Label" - not real per-device info) and Influx (which has
# no "Label" column at all). Kept as one named constant so both paths are
# demonstrably going through the exact same slice_labeling.py code path
# (the "insufficient device diversity -> per-flow clustering fallback"
# branch - see label_slices()'s docstring), not two different behaviors
# that happen to look similar.
NO_DEVICE_LABEL = "No Label"


def validate():
    """Check that the active CSV exists. Call at script startup.
    Only meaningful when DATA_SOURCE == 'csv'."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"\n[config.py] CSV not found: {DATA_PATH}"
            f"\nRun convert_all.py first, or check ACTIVE_CSV spelling."
        )
    return str(DATA_PATH)


def get_dataframe(min_flows: int | None = None):
    """
    Return the raw (pre-standardization) flow DataFrame regardless of
    DATA_SOURCE. Scripts should call this instead of reading
    ACTIVE_CSV/DATA_PATH directly, so they work the same way whether
    data comes from a CSV or live from InfluxDB.

    - DATA_SOURCE == "csv"    -> preprocessing.load_data(validate()) -
      reads the whole file regardless of min_flows;
    - DATA_SOURCE == "influx" -> influx_reader.fetch_latest_flows(n=...)

    min_flows: the MINIMUM number of flows the caller actually needs.
    Only affects the influx path. Training (build_windowed_graphs /
    build_windowed_graphs_from_df) wants a large historical pull to
    build many windows, so it doesn't pass this and gets
    INFLUX_FLOW_COUNT. Live inference (predict_fused.py) wants exactly
    enough for one window as of right now - it passes its own
    window_size (from the trained checkpoint) here so its correctness
    never depends on whatever INFLUX_FLOW_COUNT happens to be tuned to
    for training. The larger of the two is used, so this can only ever
    ask for MORE than the configured default, never less.

    Feed the result into preprocessing.preprocess_df(...).
    """
    if DATA_SOURCE == "csv":
        from preprocessing import load_data
        df = load_data(validate())
    elif DATA_SOURCE == "influx":
        from influx_reader import fetch_latest_flows
        n = INFLUX_FLOW_COUNT if min_flows is None else max(INFLUX_FLOW_COUNT, min_flows)
        df = fetch_latest_flows(
            n=n,
            lookback_hours=INFLUX_LOOKBACK_HOURS,
            measurement=ACTIVE_MEASUREMENT,
        )
        if df.empty:
            raise RuntimeError(
                "InfluxDB query returned no rows. Check EngineFlow.py is "
                "running, INFLUX_LOOKBACK_HOURS is wide enough"
                "INFLUX_* environment variables point at the right bucket/org."
            )
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {DATA_SOURCE!r} (use 'csv' or 'influx')")

    # FALLBACK ONLY - the primary slice signal for Influx data is now the
    # "Slice" column carried straight through from EngineFlow.py's "slice"
    # tag (see EngineFlow.py section 1b and preprocessing.preprocess_df's
    # SLICE_COLUMN passthrough) - that's a real, IP-derived label, not a
    # re-derived guess, so when it's present preprocess_df() uses it as-is
    # and never calls label_slices() at all.
    #
    # This block only matters if that "Slice" column ISN'T present (e.g.
    # older Influx measurements written before EngineFlow.py was updated
    # to tag flows, or influx_reader.py not yet updated to surface the tag
    # as a column). In that case, preprocess_df() falls through to calling
    # label_slices(), which needs a "Label" column to even attempt slice
    # assignment and otherwise no-ops entirely (see its own early-exit +
    # module docstring) - correct for genuine live/unlabeled traffic, but
    # was ALSO incorrectly skipping slice labeling for Influx during
    # training. The real CSV's own "Label" column is itself uniformly
    # NO_DEVICE_LABEL ("No Label") with no real per-device signal, so
    # label_slices() was never actually using device identity for CSV
    # either - it already falls back to clustering individual flows by
    # traffic profile whenever device diversity is insufficient (a single
    # constant value trivially qualifies). Stamping the same constant here
    # makes this fallback path hit that identical clustering fallback
    # instead of skipping slice labeling outright - lower-signal than a
    # real "Slice" column, but better than nothing.
    if SLICE_COLUMN not in df.columns and "Label" not in df.columns:
        df["Label"] = NO_DEVICE_LABEL

    return df