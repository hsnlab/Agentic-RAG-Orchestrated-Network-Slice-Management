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

The generation itself lives in flow_generator.FlowGenerator (also used
in-process by the orchestrator); this script streams its flows one at a
time into InfluxDB and a local CSV.

Usage:
    python generate_flows.py [--checkpoint PATH]
Press 'q' + Enter to stop.
"""

import argparse
import os
import threading
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

from flow_generator import FlowGenerator, DEFAULT_CHECKPOINT_PATH, OUTPUT_COLS, UNKNOWN_SLICE

# =========================================================
# 0. PATHS & ENV
# =========================================================
# This file lives in <project_root>/Engine/generate_flows.py, and the
# .env file lives in <project_root>/.env - resolved relative to this
# file's own location so the script works regardless of the current
# working directory it's run from.
BASE_DIR = Path(__file__).resolve().parent          # .../Engine
PROJECT_ROOT = BASE_DIR.parent                       # project root (one level up)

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
            # Slice provenance for this flow's Src IP - see
            # flow_generator.IP_SLICE_MAP_PATH. This is the FINAL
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
# 1. LOAD CHECKPOINT
# =========================================================

parser = argparse.ArgumentParser(description="Stream synthetic flows from a train_vae.py checkpoint.")
parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT_PATH),
                     help=f"Path to a train_vae.py checkpoint (default: {DEFAULT_CHECKPOINT_PATH}).")
args = parser.parse_args()

checkpoint_path = Path(args.checkpoint)
generator = FlowGenerator(checkpoint_path)


# =========================================================
# 2. STREAM GENERATOR CONTROL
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
# 3. OUTPUT CONFIG
# =========================================================

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
output_file = f"generated_flows_{timestamp}.csv"
write_header = True

# =========================================================
# 4. GENERATION LOOP
# =========================================================

print("\n[RUNNING FLOW GENERATOR]")
print(f"Checkpoint: {checkpoint_path}")
print("Press 'q' + Enter to stop\n")

influx = InfluxWriter()
while state.running:
    # One flow per step, stamped with the current UTC time - see
    # flow_generator.FlowGenerator for how each flow is made.
    df_row = generator.generate(1)[OUTPUT_COLS]

    # ---------------- SAVE ----------------
    # Local CSV keeps the original CICFlowMeter-style schema - Slice isn't
    # part of that, it's metadata for the Influx path only.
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

del influx
