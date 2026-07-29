"""
GNN Pipeline Configuration

Edit ACTIVE_CSV to switch between CSV datasets, or set DATA_SOURCE to
"influx" to pull live synthetic flows from InfluxDB instead.
All scripts (preprocessing, features, baseline, graph_builder, train_gnn)
read from this file automatically.
"""

from pathlib import Path

# ============================================================
# EDIT THESE LINES TO SWITCH DATASET / SOURCE
# ============================================================
DATA_SOURCE = "influx"          # "csv" or "influx"
ACTIVE_CSV = "iot_flows.csv"  # only used when DATA_SOURCE == "csv"

# only used when DATA_SOURCE == "influx" — fetched by COUNT, not by time
# window, since the model needs an exact number of flows (window_size,
# 750 by default in train_fused.py/predict_fused.py) rather than
# "however many happened to land in the last N minutes".
INFLUX_FLOW_COUNT = 100000
INFLUX_LOOKBACK_HOURS = 72     # outer time bound so the count query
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
ACTIVE_MEASUREMENT = "flow_2026_07_29_10_10"  # None or exact measurement name (python -c "from influx_reader import list_measurements as l; print(l())")
# ============================================================

# Resolved absolute path — do not edit
#DATA_DIR  = Path(__file__).parent / "data_csv"
DATA_DIR = Path(__file__).parent.parent / "Engine"   # go up to root, then into engine
ACTIVE_CSV = "iot_flows.csv"
DATA_PATH = DATA_DIR / ACTIVE_CSV

# Where every script in this folder (network_traffic_model.py, train_gnn.py,
# train_fused.py, predict_fused.py) writes checkpoints/plots/predictions by
# default - anchored to THIS file's own directory (gnn/outputs), not the
# caller's current working directory, so it doesn't matter whether a script
# is run as `python gnn/train_gnn.py` from the repo root or `python
# train_gnn.py` from inside gnn/ - both land in the same gnn/outputs.
OUTPUT_DIR = Path(__file__).parent / "outputs"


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
        return load_data(validate())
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
        return df
    else:
        raise ValueError(f"Unknown DATA_SOURCE: {DATA_SOURCE!r} (use 'csv' or 'influx')")
