"""
influx_reader.py

Reads synthetic flow data written by EngineFlow.py's InfluxWriter and
returns a pandas DataFrame shaped like what preprocessing.load_data()
would produce from a CSV - so it can be dropped straight into
preprocessing.preprocess_df() (see preprocessing.py).

CONNECTION CONFIG
------------------
Set these as environment variables rather than editing this file:

    INFLUX_URL     (default: http://localhost:8086)
    INFLUX_TOKEN   (required, no default - do not hardcode this)
    INFLUX_ORG     (default: "home", matches Engine.py / EngineFlow.py)
    INFLUX_BUCKET  (default: "timestamp", matches Engine.py / EngineFlow.py)

NOTES ON THE WRITER SCHEMA (EngineFlow.InfluxWriter.save_flows)
-------------------------------------------------------------------------
- Continuous numeric values (flow_iat_mean, flow_duration, active/idle
  stats, bytes/packets per sec) are written as InfluxDB *fields*, not
  tags. Tags are indexed strings; writing near-unique continuous floats
  as tags creates a new time series per distinct value (unbounded tag
  cardinality), which degrades InfluxDB write/query performance badly
  under sustained load. Only src_ip, dst_ip, and protocol stay as tags
  here since their cardinality is bounded.
- This reader still coerces numeric columns with pd.to_numeric() after
  querying as a defensive no-op - harmless if the writer is already
  emitting floats, but protects against a future writer regression that
  reintroduces string-typed values.
- measurement_name is generated per run as
  f"flow_{datetime.now():%Y_%m_%d_%H_%M}", so a new measurement appears
  every time EngineFlow.py restarts. By default the fetch functions below
  pool across every measurement starting with "flow_" (regex prefix
  match) - fine for exploratory use, but WRONG for training: a 750-flow
  window that straddles two different runs mixes unrelated traffic and
  corrupts the IAT/active/idle stats for windows near the boundary. Pass
  `measurement=` to pin a query to exactly one run instead - use
  list_measurements() to see what's available.
"""

from __future__ import annotations
import os
import pandas as pd
from influxdb_client import InfluxDBClient
from dotenv import load_dotenv, find_dotenv

# find_dotenv() walks up from this file's directory (GNN/) until it finds
load_dotenv(find_dotenv())


# ---- connection config (env vars - never hardcode the token) ----------
INFLUX_URL    = os.environ.get("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN  = os.environ.get("INFLUX_TOKEN")
INFLUX_ORG    = os.environ.get("INFLUX_ORG", "home")
INFLUX_BUCKET = os.environ.get("INFLUX_BUCKET", "timestamp")

# Map Influx tag/field keys -> the short column names EngineFlow.py used
# when it wrote them. preprocessing.standardize_column_names() will map
# these onto the pipeline's canonical names (e.g. "Src IP" -> "Source IP").
#
# Bounded-cardinality identifiers/categoricals stay as tags (fast to
# filter/group on, cheap to index). Continuous numeric values are fields
# (see module docstring for why they can't be tags).
_TAG_COLUMNS = {
    "src_ip":   "Src IP",
    "dst_ip":   "Dst IP",
    "protocol": "Protocol",
}
_FIELD_COLUMNS = {
    "src_port":              "Src Port",
    "dst_port":               "Dst Port",
    "flow_iat_mean":          "Flow IAT Mean",
    "flow_iat_std":           "Flow IAT Std",
    "flow_duration":          "Flow Duration",
    "flow_active_mean":       "Active Mean",
    "flow_active_std":        "Active Std",
    "flow_idle_mean":         "Idle Mean",
    "flow_idle_std":          "Idle Std",
    "flow_bytes_per_sec":     "Flow Bytes/s",
    "flow_packets_per_sec":   "Flow Packets/s",
    "bwd_iat_mean":           "Bwd IAT Mean",
    "bwd_iat_std":            "Bwd IAT Std",
    # New GNN prediction targets (see preprocessing.TARGET_COLUMNS) -
    # written by EngineFlow.InfluxWriter.save_flows() as of the fields
    # added alongside the flow_iat_mean/std ones above. Despite "pkts" in
    # the field/column name, totlen_fwd_pkts/totlen_bwd_pkts are BYTE
    # totals, not packet counts - CICFlowMeter's own naming carried
    # straight through the writer; see EngineFlow.py's InfluxWriter and
    # predict_fused.py's TARGET_METADATA for the same caveat on the write
    # and consume sides respectively.
    "totlen_fwd_pkts":        "TotLen Fwd Pkts",
    "totlen_bwd_pkts":        "TotLen Bwd Pkts",
    "pkt_len_mean":           "Pkt Len Mean",
    "pkt_len_std":            "Pkt Len Std",
    "pkt_len_var":            "Pkt Len Var",
}
_NUMERIC_COLUMNS = [
    "Flow IAT Mean", "Flow IAT Std", "Flow Duration", "Active Mean",
    "Active Std", "Idle Mean", "Idle Std", "Flow Bytes/s", "Flow Packets/s",
    "Bwd IAT Mean", "Bwd IAT Std", "Protocol",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
]


def _require_token(caller: str):
    if not INFLUX_TOKEN:
        raise RuntimeError(
            f"INFLUX_TOKEN is not set. Export it as an environment "
            f"variable before calling {caller}() - do not hardcode it."
        )


def _measurement_filter(measurement: str | None, measurement_prefix: str) -> str:
    """
    Build the Flux _measurement filter expression.

    measurement given  -> exact match, e.g. r._measurement == "flow_2026_07_10_14_30"
                           (one run, one measurement - use this for training).
    measurement=None   -> prefix regex match across every "flow_*" measurement
                           (pools all runs - fine for exploring, wrong for
                           training windows that shouldn't straddle runs).
    """
    if measurement is not None:
        return f'r._measurement == "{measurement}"'
    return f'r._measurement =~ /^{measurement_prefix}/'


def list_measurements(bucket: str | None = None) -> list[str]:
    """
    List measurement names currently in the bucket (newest-looking last,
    since EngineFlow.py names them flow_YYYY_MM_DD_HH_MM and Influx
    doesn't guarantee order-.
    Use this to find the exact string to pass as `measurement=` to
    fetch_flows() / fetch_latest_flows() to train on one
    specific run instead of pooling all of them.
    """
    _require_token("list_measurements")
    bucket = bucket or INFLUX_BUCKET
    flux = f'''
    import "influxdata/influxdb/schema"
    schema.measurements(bucket: "{bucket}")
    '''
    with InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG, timeout=120_000) as client:
        tables = client.query_api().query(flux, org=INFLUX_ORG)
    return [row.get_value() for table in tables for row in table.records]


def fetch_flows(
    minutes_back: int = 60,
    measurement_prefix: str = "flow_",
    measurement: str | None = None,
) -> pd.DataFrame:
    """
    Query InfluxDB for flow points written in the last `minutes_back`
    minutes, and return a wide DataFrame with one row per flow.

    measurement=None (default) matches every measurement starting with
    `measurement_prefix` - pools every EngineFlow.py run together. Pass
    an exact `measurement=` name (see list_measurements()) to restrict
    to one run instead; see the module docstring for why that matters
    for training.

    Raises RuntimeError if INFLUX_TOKEN isn't set, and returns an empty
    DataFrame (not an error) if the query succeeds but finds no data -
    callers should check `df.empty` before handing it to preprocessing.
    """
    _require_token("fetch_flows")

    flux = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{minutes_back}m)
      |> filter(fn: (r) => {_measurement_filter(measurement, measurement_prefix)})
      |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
    '''

    with InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG, timeout=120_000) as client:
        tables = client.query_api().query(flux, org=INFLUX_ORG)

    records = []
    for table in tables:
        for row in table.records:
            rec = {"Timestamp": row.get_time()}
            for tag_key, out_name in _TAG_COLUMNS.items():
                rec[out_name] = row.values.get(tag_key)
            for field_key, out_name in _FIELD_COLUMNS.items():
                rec[out_name] = row.values.get(field_key)
            records.append(rec)

    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df

    for col in _NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def fetch_latest_flows(
    n: int = 750,
    measurement_prefix: str = "flow_",
    measurement: str | None = None,
    lookback_hours: int = 24,
) -> pd.DataFrame:
    """
    Query the most recent `n` flow points directly by count.

    measurement=None (default) matches every measurement starting with
    `measurement_prefix` - pools every EngineFlow.py run together, which
    is fine for exploring the data but WRONG for training: a 750-flow
    window that happens to straddle two separate runs mixes unrelated
    traffic and corrupts IAT/active/idle stats for windows near that
    boundary. Pass an exact `measurement=` name (see list_measurements())
    to pin the query to one run instead.

    Prefer this over fetch_flows() when the caller needs an exact number
    of flows (e.g. gnn_config.get_dataframe() for a model whose
    window_size is fixed at 750) - fetch_flows(minutes_back=...) has to
    guess how many flows fall in a time window, and that guess silently
    breaks if the generator's flow rate changes. This queries by count
    instead, with `lookback_hours` only as an outer safety bound so the
    query doesn't have to scan the entire bucket history.

    Row order is not guaranteed chronological here (Influx returns most
    recent first) - that's fine, since preprocessing.clean_data() sorts
    by Timestamp anyway before anything downstream depends on order.

    Raises RuntimeError if INFLUX_TOKEN isn't set, same as fetch_flows().
    Returns an empty DataFrame (not an error) if the query finds no data.
    """
    _require_token("fetch_latest_flows")

    flux = f'''
    from(bucket: "{INFLUX_BUCKET}")
      |> range(start: -{lookback_hours}h)
      |> filter(fn: (r) => {_measurement_filter(measurement, measurement_prefix)})
      |> pivot(rowKey: ["_time"], columnKey: ["_field"], valueColumn: "_value")
      |> sort(columns: ["_time"], desc: true)
      |> limit(n: {n})
    '''

    with InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG, timeout=120_000) as client:
        tables = client.query_api().query(flux, org=INFLUX_ORG)

    records = []
    for table in tables:
        for row in table.records:
            rec = {"Timestamp": row.get_time()}
            for tag_key, out_name in _TAG_COLUMNS.items():
                rec[out_name] = row.values.get(tag_key)
            for field_key, out_name in _FIELD_COLUMNS.items():
                rec[out_name] = row.values.get(field_key)
            records.append(rec)

    df = pd.DataFrame.from_records(records)
    if df.empty:
        return df

    for col in _NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if len(df) < n:
        print(
            f"[influx_reader] WARNING: requested last {n} flows but only "
            f"found {len(df)} within the last {lookback_hours}h. If this "
            f"persists, either EngineFlow.py isn't writing fast enough "
            f"yet, or lookback_hours is too small - widen it."
        )

    return df


if __name__ == "__main__":
    df = fetch_latest_flows(n=750)
    print("Fetched shape:", df.shape)
    print(df.head())