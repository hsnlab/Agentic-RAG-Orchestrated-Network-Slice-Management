from importlib import metadata

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import threading
import time
from datetime import datetime, UTC

from sklearn.preprocessing import StandardScaler
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
import logging

logging.basicConfig(
    level=logging.INFO
)

class InfluxWriter:
    
    def __init__(self):
        self.bucket = "timestamp"
        self.org = "home"
        self.client = InfluxDBClient(url="http://localhost:8086", token ="5zbCQobqcq3Cv5xo0KV_CTyL89gzIYJov6nHzj1LEelL-IH9LglLEy9aZ_kW5gJPKVtMmUh2iM7hfY1cDMlZRA==", org=self.org)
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

            .field("src_port", int(row["Src Port"]))
            .field("dst_port", int(row["Dst Port"]))
)
        self.write_api.write(bucket=self.bucket, org=self.org, record=point)


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv(
    r"C:\Users\bence\Desktop\RAG\Agentic-RAG-Orchestrated-Network-Slice-Management\Engine\iot_flows.csv",
    sep=','
)
train_df = df.drop(columns=[
    "Flow ID",
    "Timestamp",
    "Label",
    "Src IP",
    "Dst IP"
])



# =========================================================
# 2. KEEP IP PAIRS (Topology preservation)
# =========================================================

# Valós IP-pár pool létrehozása a topológia megőrzéséhez
ip_pairs = df[["Src IP", "Dst IP"]].drop_duplicates().values

# =========================================================
# 3. FEATURES (CIC FORMAT ONLY)
# =========================================================

feature_cols = [
    "Flow Duration",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
    "Src Port",
    "Dst Port",
    "Protocol"
]


# =========================================================
# 4. LOG TRANSFORM
# =========================================================

log_cols = ["Flow Duration", "Flow Byts/s", "Flow Pkts/s"]

for col in log_cols:
    train_df[col] = np.log1p(train_df[col].clip(lower=0))

metadata = SingleTableMetadata()
metadata.detect_from_dataframe(train_df)
metadata.update_column("Protocol", sdtype="categorical")


model = CTGANSynthesizer(
    metadata,
    epochs=500,

    verbose=True
)
print("Training started")
model.fit(train_df)

# =========================================================
# 8. STREAM GENERATOR CONTROL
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
# 9. OUTPUT CONFIG
# =========================================================

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
output_file = f"generated_iot_flows_{timestamp}.csv"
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
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std"
]

# =========================================================
# 10. GENERATION LOOP (WITH TEMPORAL RANDOM WALK & TOPOLOGY)
# =========================================================


print("\n[RUNNING IMPROVED FLOW GENERATOR]")
print("Press 'q' + Enter to stop\n")




influx = InfluxWriter()
while state.running:
    generation_start = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")

    df_row = model.sample(num_rows=1)

    df_row["Timestamp"] = generation_start

    # ---------------- IP TOPOLÓGIA JAVÍTÁS ----------------
    # Valós, adathalmazból származó IP-pár kiválasztása
    selected_pair = ip_pairs[np.random.choice(len(ip_pairs))]
    df_row["Src IP"] = selected_pair[0]
    df_row["Dst IP"] = selected_pair[1]

    # ---------------- POSTPROCESS ----------------
    df_row["Protocol"] = df_row["Protocol"].astype(int)
    df_row["Src Port"] = df_row["Src Port"].clip(0, 65535).astype(int)
    df_row["Dst Port"] = df_row["Dst Port"].clip(0, 65535).astype(int)

    for col in log_cols:
        df_row[col] = np.expm1(df_row[col].clip(lower=0))

    numeric_cols = df_row.select_dtypes(include=[np.number]).columns
    df_row[numeric_cols] = df_row[numeric_cols].clip(lower=0)

    # ---------------- FORMAT FIX ----------------
    df_row = df_row[output_cols]

    # ---------------- SAVE ----------------
    df_row.to_csv(
        output_file,
        mode="a",
        header=write_header,
        index=False,
        sep=";"
    )

    write_header = False

    print(df_row.iloc[0].to_dict())
    influx.save_flows(df_row.iloc[0].to_dict())
    
    time.sleep(0.05)

try:
    influx.write_api.close()
    influx.client.close()
except Exception as e:
    print(e)

del influx