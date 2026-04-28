import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import threading
import time

import torch
import torch.nn as nn
import torch.optim as optim

# ======================
# 1. LOAD + CLEAN
# ======================
df = pd.read_csv("flows.csv", sep=';')

# oszlopok átnevezése
df = df.rename(columns={
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
    "Dst Port": "Destination Port",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s"
})

# INF / NaN FIX
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

# ======================
# 2. FEATURE LISTA
# ======================
feature_cols = [
    "Source IP",
    "Destination IP",
    "Source Port",
    "Destination Port",
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std"
]

# ======================
# 3. IP ENCODING
# ======================
def ip_to_int(ip):
    try:
        parts = list(map(int, str(ip).split(".")))
        return sum([parts[i] << (8 * (3 - i)) for i in range(4)])
    except:
        return 0

def int_to_ip(num):
    try:
        num = int(num)
        return ".".join(str((num >> (8 * i)) & 255) for i in reversed(range(4)))
    except:
        return "0.0.0.0"

df["Source IP"] = df["Source IP"].apply(ip_to_int)
df["Destination IP"] = df["Destination IP"].apply(ip_to_int)

# ======================
# 4. LOG SCALING (STABILITÁS)
# ======================
for col in feature_cols:
    if col not in ["Source IP", "Destination IP"]:
        df[col] = np.log1p(df[col])

# ======================
# 5. PROTOCOL ONE-HOT
# ======================
df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

# ======================
# 6. FEATURE MATRIX
# ======================
X = df[feature_cols + proto_cols].astype(np.float32)

train_df, test_df = train_test_split(X, test_size=0.2, random_state=42)

# ======================
# 7. NORMALIZÁLÁS
# ======================
scaler = StandardScaler()

X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
X_train = torch.tensor(X_train, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 16

# ======================
# 8. VAE MODEL
# ======================
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        logvar = torch.clamp(logvar, -10, 10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

model = VAE(input_dim, latent_dim)

# ======================
# 9. LOSS
# ======================
def loss_fn(recon_x, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon_x, x)

    logvar = torch.clamp(logvar, -10, 10)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + kld

optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======================
# 10. TRAIN
# ======================
epochs = 5
batch_size = 64

for epoch in range(epochs):
    model.train()
    perm = torch.randperm(X_train.size(0))

    total_loss = 0

    for i in range(0, X_train.size(0), batch_size):
        batch = X_train[perm[i:i+batch_size]]

        optimizer.zero_grad()
        recon, mu, logvar = model(batch)

        loss = loss_fn(recon, batch, mu, logvar)

        if torch.isnan(loss):
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ======================
# 11. CONTROL THREAD
# ======================
class State:
    def __init__(self):
        self.running = True

def control(state):
    while state.running:
        if input() == "q":
            state.running = False
            print("\nStopping generation...")

# ======================
# PROTOCOLS (NUMERIC!)
# ======================
protocols = [6, 17, 0]
probabilities = [0.8, 0.15, 0.05]

# ======================
# 12. GENERATION LOOP
# ======================
state = State()
threading.Thread(target=control, args=(state,), daemon=True).start()

model.eval()

print("\n[RUNNING] VAE generator")
print("[CONTROL] press 'q' + Enter\n")

while state.running:

    with torch.no_grad():
        z = torch.randn(1, latent_dim)
        out = model.decode(z).cpu().numpy()

    out = scaler.inverse_transform(out)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    df_out = pd.DataFrame(out, columns=X.columns)

    
    proto_values = df_out[proto_cols].iloc[0].values

    if np.max(proto_values) < 0.3:
        proto_num = np.random.choice(protocols, p=probabilities)
    else:
        proto_num = int(proto_cols[np.argmax(proto_values)].replace("Protocol_", ""))

    # numeric -> string mapping
    if proto_num == 6:
        protocol = "TCP"
    elif proto_num == 17:
        protocol = "UDP"
    else:
        protocol = "Other"

    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol

    # ======================
    # LOG VISSZAALAKÍTÁS
    # ======================
    for col in feature_cols:
        if col not in ["Source IP", "Destination IP"]:
            df_out[col] = np.expm1(df_out[col])

    # ======================
    # IP VISSZA
    # ======================
    df_out["Source IP"] = df_out["Source IP"].apply(int_to_ip)
    df_out["Destination IP"] = df_out["Destination IP"].apply(int_to_ip)

    # ======================
    # PORT FIX
    # ======================
    df_out["Source Port"] = df_out["Source Port"].clip(0, 65535).astype(int)
    df_out["Destination Port"] = df_out["Destination Port"].clip(0, 65535).astype(int)

    # ======================
    # NUMERIC CLEANUP
    # ======================
    for col in feature_cols:
        if col not in ["Source IP", "Destination IP"]:
            df_out[col] = df_out[col].clip(lower=0)

    print(df_out.iloc[0])

    # ======================
    # SAVE
    # ======================
    output_file = "generated_flows.csv"
    write_header = not pd.io.common.file_exists(output_file)

    df_out.to_csv(
        output_file,
        mode='a',
        header=write_header,
        index=False
    )

    time.sleep(0.2)