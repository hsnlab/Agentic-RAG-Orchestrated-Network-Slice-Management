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

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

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

df["Protocol"] = df["Protocol"].astype(float)

# =========================================================
# 4. LOG TRANSFORM
# =========================================================

log_cols = ["Flow Duration", "Flow Byts/s", "Flow Pkts/s"]

for col in log_cols:
    df[col] = np.log1p(df[col].clip(lower=0))

# =========================================================
# 5. NORMALIZATION
# =========================================================

scaler = StandardScaler()
X = scaler.fit_transform(df[feature_cols].values)
X = torch.tensor(X, dtype=torch.float32)

# =========================================================
# 6. VAE MODEL
# =========================================================

input_dim = X.shape[1]
latent_dim = 32

class FlowVAE(nn.Module):

    def __init__(self):
        super().__init__()

        self.enc = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)

        self.dec = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.ReLU()
        )

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def reparam(self, mu, logvar):
        logvar = torch.clamp(logvar, -10, 10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparam(mu, logvar)
        return self.decode(z), mu, logvar

# =========================================================
# 7. TRAINING
# =========================================================

model = FlowVAE()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def loss_fn(recon, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon, x)

    # Finomabb KLD súlyozás a sűrűbb látens térért (OOD elkerülése)
    kld = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return recon_loss + 0.01 * kld

epochs = 5
batch_size = 64

for epoch in range(epochs):

    perm = torch.randperm(X.size(0))
    total_loss = 0

    for i in range(0, X.size(0), batch_size):

        batch = X[perm[i:i+batch_size]]

        optimizer.zero_grad()

        recon, mu, logvar = model(batch)

        loss = loss_fn(recon, batch, mu, logvar)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1} | Loss: {total_loss:.4f}")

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

model.eval()

print("\n[RUNNING IMPROVED FLOW GENERATOR]")
print("Press 'q' + Enter to stop\n")

# Kezdő látens vektor (nincs szorzás 3-mal, így elkerüljük az OOD robbanást)
z = torch.randn(1, latent_dim)

influx = InfluxWriter()
while state.running:
    generation_start = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")

    # Időbeli folytonosság biztosítása: Random Walk a látens térben
    noise = torch.randn(1, latent_dim) * 0.2
    z = 0.9 * z + 0.1 * noise

    with torch.no_grad():
        flow = model.decode(z).numpy()

    flow = scaler.inverse_transform(flow)
    flow = np.nan_to_num(flow)

    df_row = pd.DataFrame(flow, columns=feature_cols)
    df_row["Timestamp"] = generation_start

    # ---------------- IP TOPOLÓGIA JAVÍTÁS ----------------
    # Valós, adathalmazból származó IP-pár kiválasztása
    selected_pair = ip_pairs[np.random.choice(len(ip_pairs))]
    df_row["Src IP"] = selected_pair[0]
    df_row["Dst IP"] = selected_pair[1]

    # ---------------- POSTPROCESS ----------------
    df_row["Protocol"] = df_row["Protocol"].round().clip(0, 255)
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