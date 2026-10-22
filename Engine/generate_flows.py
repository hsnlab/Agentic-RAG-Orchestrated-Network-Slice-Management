"""
generate_flows.py
====================
Streams synthetic flows using a checkpoint produced by train_vae.py.
Loads everything (VAE weights, scaler, per-IP behavior profiles, topology
bootstrap pool, target-identity blend means) from that ONE checkpoint file
- never touches iot_flows.csv, never fits a scaler, never runs any
training. Run train_vae.py first (and again whenever you want to retrain
on new/updated data); run this script any number of times against the
same checkpoint, independently of training.

Usage:
    python generate_flows.py [--checkpoint PATH]
Press 'q' + Enter to stop.
"""

import argparse
import json
import os
import threading
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from flow_vae_model import FlowVAE

# =========================================================
# 0. PATHS & ENV
# =========================================================
# This file lives in <project_root>/Engine/generate_flows.py, and the
# .env file lives in <project_root>/.env - resolved relative to this
# file's own location so the script works regardless of the current
# working directory it's run from.
BASE_DIR = Path(__file__).resolve().parent          # .../Engine
PROJECT_ROOT = BASE_DIR.parent                       # project root (one level up)
DEFAULT_CHECKPOINT_PATH = BASE_DIR / "vae_artifacts" / "vae_checkpoint.pt"

load_dotenv(PROJECT_ROOT / ".env")

INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
INFLUX_ORG = os.getenv("INFLUX_ORG", "home")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "timestamp")

if not INFLUX_TOKEN:
    raise RuntimeError(
        "INFLUX_TOKEN is not set. Add it to your .env file at the "
        "project root (see .env.example)."
    )


class InfluxWriter:

    def __init__(self):
        self.bucket = INFLUX_BUCKET
        self.org = INFLUX_ORG
        self.client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=self.org)
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self.measurement_name = (
        f"flow_{datetime.now().strftime('%Y_%m_%d_%H_%M')}"
        )

    def save_flows(self, row):
        point = (
        Point(self.measurement_name)
            .tag("src_ip", row["Src IP"])
            .tag("dst_ip", row["Dst IP"])
            .tag("protocol", str(row["Protocol"]))
            # Slice provenance for this flow's Src IP - see section 1
            # below (IP_SLICE_MAP / slice_for_ip()). This is the FINAL
            # slice value itself (one of SLICE_CLASSES, or "Unknown"), NOT
            # a device-label string - deliberately tagged "slice", not
            # "label", so it's never mistaken for slice_labeling.py's
            # DEVICE_LABEL_COLUMN input. Feeding this back in as "Label"
            # would be wrong: label_slices() re-derives a slice from
            # Label via keyword-matching/clustering rather than trusting
            # it verbatim, so a Label value of "eMBB" could get
            # reassigned to a different slice by that process. This tag
            # is meant to be read back as the "Slice" column directly
            # (see preprocessing.preprocess_df's SLICE_COLUMN passthrough)
            # and trusted as-is, bypassing label_slices() entirely for
            # rows that already carry it. Written as a tag (not a field)
            # since it's a low-cardinality categorical value used for
            # filtering/grouping, matching src_ip/dst_ip/protocol.
            .tag("slice", row.get("Slice", UNKNOWN_SLICE))

            .field("flow_duration", float(row["Flow Duration"]))
            .field("flow_bytes_per_sec", float(row["Flow Byts/s"]))
            .field("flow_packets_per_sec", float(row["Flow Pkts/s"]))

            .field("flow_iat_mean", float(row["Flow IAT Mean"]))
            .field("flow_iat_std", float(row["Flow IAT Std"]))

            .field("fwd_iat_mean", float(row["Fwd IAT Mean"]))
            .field("fwd_iat_std", float(row["Fwd IAT Std"]))

            .field("bwd_iat_mean", float(row["Bwd IAT Mean"]))
            .field("bwd_iat_std", float(row["Bwd IAT Std"]))

            .field("flow_active_mean", float(row["Active Mean"]))
            .field("flow_active_std", float(row["Active Std"]))

            .field("flow_idle_mean", float(row["Idle Mean"]))
            .field("flow_idle_std", float(row["Idle Std"]))

            # GNN prediction targets (see preprocessing.TARGET_COLUMNS -
            # the model predicts these 5 in addition to Flow IAT Mean/Std
            # above, not "Flow Bytes/s"). Field names are the literal
            # snake_case of the CICFlowMeter column name, same convention
            # as every field above - NOT semantically renamed, so despite
            # "pkts" in the name, totlen_fwd_pkts/totlen_bwd_pkts are BYTE
            # totals (CICFlowMeter's own naming quirk - "TotLen" = total
            # length in bytes - carried straight through). See
            # predict_fused.py's TARGET_METADATA for the same caveat on
            # the consumer side.
            #
            # influx_reader.py's _FIELD_COLUMNS must map these 5 field
            # names back to "TotLen Fwd Pkts" / "TotLen Bwd Pkts" /
            # "Pkt Len Mean" / "Pkt Len Std" / "Pkt Len Var" columns - the
            # same rename gnn_config.get_dataframe()/preprocessing.py
            # assume already happens for flow_bytes_per_sec -> "Flow
            # Bytes/s" etc.
            .field("totlen_fwd_pkts", float(row["TotLen Fwd Pkts"]))
            .field("totlen_bwd_pkts", float(row["TotLen Bwd Pkts"]))
            .field("pkt_len_mean", float(row["Pkt Len Mean"]))
            .field("pkt_len_std", float(row["Pkt Len Std"]))
            .field("pkt_len_var", float(row["Pkt Len Var"]))

            .field("src_port", int(row["Src Port"]))
            .field("dst_port", int(row["Dst Port"]))
)
        self.write_api.write(bucket=self.bucket, org=self.org, record=point)


# =========================================================
# 1. SOURCE IP -> SLICE MAP
# =========================================================
# Built by `python slice_labeling.py` (with gnn_config.DATA_SOURCE == "csv")
# from the SAME iot_flows.csv train_vae.py trained on - one slice per real
# Source IP, via label_slices()'s per-flow clustering fallback (mode
# across that IP's flows). Since every synthetic flow below is generated
# from a per-Src-IP latent centroid fit on that same CSV (loaded from the
# checkpoint below), a generated flow for a given src_ip is the synthetic
# twin of that real IP's traffic - so tagging it with that real IP's
# slice is a real label, not a guess re-derived from synthetic (and
# therefore less reliable) feature values.
IP_SLICE_MAP_PATH = BASE_DIR / "ip_slice_map.json"
UNKNOWN_SLICE = "Unknown"

if IP_SLICE_MAP_PATH.exists():
    with open(IP_SLICE_MAP_PATH) as f:
        IP_SLICE_MAP: dict[str, str] = json.load(f)
    print(f"[generate_flows] Loaded {len(IP_SLICE_MAP)} Source IP -> Slice "
          f"entries from {IP_SLICE_MAP_PATH}")
else:
    IP_SLICE_MAP = {}
    print(
        f"[generate_flows] WARNING: {IP_SLICE_MAP_PATH} not found - every "
        f"generated flow will be tagged '{UNKNOWN_SLICE}'. Run "
        f"`python slice_labeling.py` (with gnn_config.DATA_SOURCE == "
        f"'csv') once to generate it, then restart this script."
    )


def slice_for_ip(ip: str) -> str:
    return IP_SLICE_MAP.get(ip, UNKNOWN_SLICE)


# =========================================================
# 2. LOAD CHECKPOINT
# =========================================================

parser = argparse.ArgumentParser(description="Stream synthetic flows from a train_vae.py checkpoint.")
parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH),
                     help=f"Path to a train_vae.py checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).")
args = parser.parse_args()

checkpoint_path = Path(args.checkpoint)
if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"No VAE checkpoint at {checkpoint_path}. Run `python train_vae.py` "
        f"first (it writes to {DEFAULT_CHECKPOINT_PATH} by default)."
    )

ckpt = torch.load(checkpoint_path, weights_only=False)
print(f"[generate_flows] Loaded checkpoint '{checkpoint_path}' "
      f"(trained_at={ckpt.get('trained_at', '?')}, "
      f"source_csv={ckpt.get('source_csv', '?')}, "
      f"n_real_rows={ckpt.get('n_real_rows', '?')})")

model = FlowVAE(ckpt["input_dim"], ckpt["latent_dim"])
model.load_state_dict(ckpt["model_state"])
model.eval()

scaler = ckpt["scaler"]
feature_cols = ckpt["feature_cols"]
log_cols = ckpt["log_cols"]
LOG_COL_BOUNDS = ckpt["log_col_bounds"]

IP_CENTROIDS_T = ckpt["ip_centroids"]
_GLOBAL_MEAN_T = ckpt["global_mean"]
latent_dim = ckpt["latent_dim"]

REAL_PAIRS = ckpt["real_pairs"]
REAL_PAIR_WEIGHTS = ckpt["real_pair_weights"]

AR_RHO = ckpt["ar_rho"]
DRIFT_SCALE = ckpt["drift_scale"]

TARGET_BLEND_COLS = ckpt["target_blend_cols"]
FEATURE_IP_MEANS = ckpt["feature_ip_means"]
TARGET_IDENTITY_BLEND_WEIGHT = ckpt["target_identity_blend_weight"]
# Derived fresh from feature_cols + TARGET_BLEND_COLS rather than
# persisted directly - trivial to recompute, and recomputing means it
# can never silently go stale relative to feature_cols if the checkpoint
# format changes.
_target_blend_idx = [feature_cols.index(c) for c in TARGET_BLEND_COLS]


# =========================================================
# 3. TOPOLOGY + BEHAVIOR PROFILE + TEMPORAL DRIFT SAMPLING
# =========================================================
# See train_vae.py's section 6 docstring for the full design rationale
# (topology bootstrap-resampling, per-IP latent centroids, AR(1) drift).
# Everything DATA-dependent (IP_CENTROIDS_T, REAL_PAIRS/WEIGHTS) came from
# the checkpoint above; _global_z_drift is live per-process state that
# starts fresh every time this script runs (there's no meaningful "drift
# state" to persist between separate generation runs).

def sample_real_pair():
    idx = np.random.choice(len(REAL_PAIRS), p=REAL_PAIR_WEIGHTS)
    return REAL_PAIRS[idx]


def centroid_for_ip(ip):
    """Real IPs (drawn from REAL_PAIRS, so always in IP_CENTROIDS_T) get
    their own centroid. Fallback exists only for safety."""
    return IP_CENTROIDS_T.get(ip, _GLOBAL_MEAN_T)


_global_z_drift = torch.zeros(latent_dim)


def next_flow_z():
    """One step: pick a topologically-realistic (src, dst) pair, and a z
    that's both IP-behavior-coupled (via that src's OWN centroid) and
    temporally smooth (via the global AR(1) drift, independent of which
    pair got picked). Returns (src, dst, z)."""
    global _global_z_drift
    src, dst = sample_real_pair()
    centroid = centroid_for_ip(src)
    eps = torch.randn(latent_dim)
    _global_z_drift = AR_RHO * _global_z_drift + (1 - AR_RHO ** 2) ** 0.5 * eps
    z = (centroid + DRIFT_SCALE * _global_z_drift).unsqueeze(0)
    return src, dst, z


# =========================================================
# 4. DIRECT PER-TARGET IDENTITY BLEND (applied live)
# =========================================================
# See train_vae.py's section 7 docstring for the full derivation of why
# w=0.5 (TARGET_IDENTITY_BLEND_WEIGHT, loaded from the checkpoint above)
# reproduces each of the 7 target columns' real ICC without needing a
# per-column weight. FEATURE_IP_MEANS (the per-IP real means this blends
# toward) is precomputed and persisted - only the blend itself happens
# here, per generated flow.

def blend_target_identity(flow_row: np.ndarray, src_ip: str) -> np.ndarray:
    """
    flow_row: model.decode(z)'s raw (1, input_dim) output, in X-space
    (BEFORE scaler.inverse_transform). Mutates and returns flow_row with
    TARGET_BLEND_COLS pulled toward src_ip's own real per-column mean.
    """
    ip_means = FEATURE_IP_MEANS.get(src_ip)
    if ip_means is None:
        return flow_row  # unseen IP (shouldn't happen - src comes from REAL_PAIRS)
    w = TARGET_IDENTITY_BLEND_WEIGHT
    flow_row[0, _target_blend_idx] = w * ip_means + (1 - w) * flow_row[0, _target_blend_idx]
    return flow_row


# =========================================================
# 5. STREAM GENERATOR CONTROL
# =========================================================

class State:
    def __init__(self):
        self.running = True

def control(state):
    while state.running:

        if input() == "q":
            state.running = False
            print("Stopping generator...")

state = State()

threading.Thread(
    target=control,
    args=(state,),
    daemon=True
).start()

# =========================================================
# 6. OUTPUT CONFIG
# =========================================================

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
output_file = f"generated_flows_{timestamp}.csv"
write_header = True

output_cols = [
    "Timestamp",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Flow Byts/s",
    "Flow Pkts/s",
    "TotLen Fwd Pkts",  # GNN prediction target - see train_vae.py's feature_cols
    "TotLen Bwd Pkts",  # GNN prediction target - see train_vae.py's feature_cols
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Pkt Len Mean",     # GNN prediction target - see train_vae.py's feature_cols
    "Pkt Len Std",      # GNN prediction target - see train_vae.py's feature_cols
    "Pkt Len Var",      # GNN prediction target - see train_vae.py's feature_cols
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
    "Slice"   # see section 1 above - not a real CICFlowMeter column;
              # dropped from the LOCAL CSV write below (via .drop()) so
              # that file keeps the original schema, but kept here so it
              # survives into the dict passed to influx.save_flows(),
              # which needs it to set the "slice" tag.
]

# =========================================================
# 7. GENERATION LOOP
# =========================================================

print("\n[RUNNING FLOW GENERATOR]")
print(f"Checkpoint: {checkpoint_path}")
print("Press 'q' + Enter to stop\n")

influx = InfluxWriter()
while state.running:
    generation_start = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")

    # z, Src IP, and Dst IP all come from the same step - see section 3
    # above for how this keeps IP<->feature coupling, graph topology, and
    # temporal structure each independently tunable.
    src_ip, dst_ip, z = next_flow_z()

    with torch.no_grad():
        flow = model.decode(z).numpy()

    # Direct per-target ICC correction - see section 4 above. Must run
    # BEFORE inverse_transform (blend is derived/calibrated in X-space,
    # i.e. post-log1p+StandardScaler - the same space decode() outputs
    # into - not in real units).
    flow = blend_target_identity(flow, src_ip)

    flow = scaler.inverse_transform(flow)
    flow = np.nan_to_num(flow)

    df_row = pd.DataFrame(flow, columns=feature_cols)
    df_row["Timestamp"] = generation_start

    # ---------------- IPs ----------------
    df_row["Src IP"] = src_ip
    df_row["Dst IP"] = dst_ip

    # ---------------- SLICE LABEL ----------------
    # See section 1 above - this is the same slice the real src_ip's
    # flows in iot_flows.csv were assigned (SLICE_COLUMN itself, not a
    # device label to re-derive from), not something re-derived from this
    # synthetic row's own (noisier) feature values.
    df_row["Slice"] = slice_for_ip(src_ip)

    # ---------------- POSTPROCESS ----------------
    df_row["Protocol"] = df_row["Protocol"].round().clip(0, 255)

    df_row["Src Port"] = df_row["Src Port"].clip(0, 65535).astype(int)
    df_row["Dst Port"] = df_row["Dst Port"].clip(0, 65535).astype(int)

    for col in log_cols:
        lo, hi = LOG_COL_BOUNDS[col]
        # Clip in log-space, BEFORE expm1. expm1 is convex, so a decoder
        # value that drifts past what training ever produced gets
        # amplified exponentially in real-space if clipped only with
        # lower=0 afterward (e.g. expm1(60) ~= 1e26). Clipping here to
        # the real data's own observed range keeps generated flows
        # numerically inside the space the downstream scaler/model
        # pipeline was actually built for.
        df_row[col] = np.expm1(df_row[col].clip(lower=lo, upper=hi))

    numeric_cols = df_row.select_dtypes(include=[np.number]).columns
    df_row[numeric_cols] = df_row[numeric_cols].clip(lower=0)

    # ---------------- FORMAT FIX ----------------
    df_row = df_row[output_cols]

    # ---------------- SAVE ----------------
    # Local CSV keeps the original CICFlowMeter-style schema - Slice isn't
    # part of that, it's metadata for the Influx path only (see section 1).
    df_row.drop(columns=["Slice"]).to_csv(
        output_file,
        mode="a",
        header=write_header,
        index=False,
        sep=";"
    )

    write_header = False

    print(df_row.iloc[0].to_dict())
    influx.save_flows(df_row.iloc[0].to_dict())


try:
    influx.write_api.close()
    influx.client.close()
except Exception as e:
    print(e)

<<<<<<< HEAD
del influx
=======
del influx
>>>>>>> e5c8ac61dea2d1aa08758d07bc754c12d839642f
