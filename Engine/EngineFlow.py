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
# 1. LOAD + CLEAN (KRITIKUS FIX)
# ======================
df = pd.read_csv("flows.csv")

# INF / NaN FIX
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

# ======================
# 2. FEATURE LISTA
# ======================
feature_cols = [
    "Source IP",
    "Destination IP",
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Bwd IAT Mean",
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
# 4. PROTOCOL ONE-HOT
# ======================
df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

# ======================
# 5. FEATURE MATRIX (SAFE CAST)
# ======================
X = df[feature_cols + proto_cols].astype(np.float32)

train_df, test_df = train_test_split(X, test_size=0.2, random_state=42)

# ======================
# 6. NORMALIZÁLÁS
# ======================
scaler = StandardScaler()

X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
X_train = torch.tensor(X_train, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 16

# ======================
# 7. VAE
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
# 8. LOSS (STABIL)
# ======================
def loss_fn(recon_x, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon_x, x)

    # KLD stabilizálás
    logvar = torch.clamp(logvar, -10, 10)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    return recon_loss + kld

optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======================
# 9. TRAIN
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
# 10. CONTROL THREAD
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
# PROTOCOLS
# ======================
protocols = ['TCP', 'UDP', 'DNS', 'TLS', 'HTTP', 'TLSv1.2', 'IPv6']
probabilities = [0.70, 0.15, 0.05, 0.07, 0.01, 0.01, 0.01]

# ======================
# 11. GENERATION LOOP
# ======================
state = State()
threading.Thread(target=control, args=(state,), daemon=True).start()

model.eval()

print("\n[RUNNING] STABLE VAE generator")
print("[CONTROL] press 'q' + Enter\n")

while state.running:

    with torch.no_grad():
        z = torch.randn(1, latent_dim)
        out = model.decode(z).cpu().numpy()

    out = scaler.inverse_transform(out)
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    df_out = pd.DataFrame(out, columns=X.columns)

    # ======================
    # IP FIX
    # ======================
    df_out["Source IP"] = df_out["Source IP"].apply(lambda x: int_to_ip(x))
    df_out["Destination IP"] = df_out["Destination IP"].apply(lambda x: int_to_ip(x))

    # ======================
    # PROTOCOL FIX
    # ======================
    proto_values = df_out[proto_cols].iloc[0].values

    if np.max(proto_values) < 0.3:
        protocol = np.random.choice(protocols, p=probabilities)
    else:
        protocol = proto_cols[np.argmax(proto_values)].replace("Protocol_", "")

    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol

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