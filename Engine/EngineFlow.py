import pandas as pd
import numpy as np
import random
import threading
import time
from collections import defaultdict

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim

# =========================================================
# 1. LOAD + CLEAN
# =========================================================
# Feltételezve, hogy a flows.csv létezik
try:
    df = pd.read_csv("flows.csv", sep=';')
except FileNotFoundError:
    # Dummy adatok teszteléshez, ha nincs fájl
    df = pd.DataFrame(np.random.rand(100, 15), columns=[
        "Source Port", "Destination Port", "Flow Duration", "Flow Bytes/s",
        "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Bwd IAT Mean",
        "Bwd IAT Std", "Active Mean", "Active Std", "Idle Mean", "Idle Std", "Protocol", "Label"
    ])

df = df.rename(columns={
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
    "Dst Port": "Destination Port",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s"
})

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

# =========================================================
# 2. FEATURES
# =========================================================
feature_cols = [
    "Source Port", "Destination Port", "Flow Duration", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Bwd IAT Mean",
    "Bwd IAT Std", "Active Mean", "Active Std", "Idle Mean", "Idle Std"
]

# =========================================================
# 3. PROTOCOL ENCODING
# =========================================================
df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

# =========================================================
# 4. LOG SCALE
# =========================================================
for col in feature_cols:
    df[col] = np.log1p(df[col].clip(lower=0))

# =========================================================
# 5. MATRIX
# =========================================================
X = df[feature_cols + proto_cols].astype(np.float32)
train_df, _ = train_test_split(X, test_size=0.2, random_state=42)

# =========================================================
# 6. NORMALIZATION
# =========================================================
scaler = StandardScaler()
X_train_np = scaler.fit_transform(train_df.values)
X_train_np = np.nan_to_num(X_train_np)
X_train = torch.tensor(X_train_np, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 32  # Megemelt dimenzió a jobb reprezentációért

# =========================================================
# 7. VAE (Tisztított architektúra)
# =========================================================
class TemporalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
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
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

# =========================================================
# 8. INIT & LOSS (Javítva: sum és súlyozás)
# =========================================================
model = TemporalVAE(input_dim, latent_dim)
optimizer = optim.Adam(model.parameters(), lr=0.001)

def loss_fn(recon_x, x, mu, logvar):
    # MSE sum-mal, hogy ne nyomja el a KLD-t túl hamar
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='sum')
    # KLD szabályozva
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + 0.01 * kld) / recon_x.size(0)

# =========================================================
# 9. TRAIN
# =========================================================
epochs = 50
batch_size = 64

for epoch in range(epochs):
    model.train()
    perm = torch.randperm(X_train.size(0))
    total_loss = 0
    for i in range(0, X_train.size(0), batch_size):
        indices = perm[i:i+batch_size]
        batch = X_train[indices]
        optimizer.zero_grad()
        recon, mu, logvar = model(batch)
        loss = loss_fn(recon, batch, mu, logvar)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}, Loss: {total_loss / (X_train.size(0)/batch_size):.4f}")

# =========================================================
# 10. ROLE MODELLING & NODES (Marad az eredeti logikád)
# =========================================================
ROLE_PORTS = {"client": [443, 80], "web_server": [80, 443, 8080], "db_server": [3306, 5432], 
              "dns_server": [53], "iot": [1883, 8883], "scanner": [22, 80, 443]}

COMM_RULES = {"client": ["web_server", "dns_server"], "web_server": ["client", "db_server", "dns_server"],
              "db_server": ["web_server"], "iot": ["web_server"], "scanner": ["client", "web_server", "iot"],
              "dns_server": ["client", "web_server"]}

ROLE_DISTRIBUTION = [("client", 0.55), ("web_server", 0.15), ("db_server", 0.05), ("dns_server", 0.05), ("iot", 0.15), ("scanner", 0.05)]
ROLE_CONNECTIONS = {"client": (3, 8), "web_server": (6, 15), "db_server": (3, 10), "dns_server": (10, 30), "iot": (2, 5), "scanner": (10, 40)}

def weighted_role():
    r = random.random()
    cumulative = 0
    for role, p in ROLE_DISTRIBUTION:
        cumulative += p
        if r <= cumulative: return role
    return "client"

class Node:
    def __init__(self, ip, role):
        self.ip = ip
        self.role = role
        self.activity = random.uniform(0.5, 2.0)
        self.latent = torch.randn(1, latent_dim)
        self.peers = []
        self.trend = random.uniform(0.999, 1.001) # Kisebb trend a stabilitásért

def random_ip():
    return f"{random.randint(10, 120)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}"

nodes = {ip: Node(ip, weighted_role()) for ip in [random_ip() for _ in range(200)]} # Kevesebb node a példához
role_index = defaultdict(list)
for node in nodes.values(): role_index[node.role].append(node)

for node in nodes.values():
    for target_role in COMM_RULES[node.role]:
        candidates = role_index[target_role]
        if not candidates: continue
        selected = random.sample(candidates, min(random.randint(*ROLE_CONNECTIONS[node.role]), len(candidates)))
        for peer in selected:
            if peer.ip != node.ip and peer not in node.peers: node.peers.append(peer)

# =========================================================
# 11. GENERATION LOGIC (Javítva: stabilitás)
# =========================================================
def decode_latent(z):
    with torch.no_grad():
        out = model.decode(z).cpu().numpy()
    out = scaler.inverse_transform(out)
    df_out = pd.DataFrame(out, columns=X.columns)
    
    # Protokoll visszafejtés
    proto_values = df_out[proto_cols].iloc[0].values
    proto_num = int(proto_cols[np.argmax(proto_values)].replace("Protocol_", ""))
    protocol = "TCP" if proto_num == 6 else ("UDP" if proto_num == 17 else "Other")
    
    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol
    for col in feature_cols:
        df_out[col] = np.expm1(df_out[col]).clip(lower=0)
    
    return df_out.iloc[0]

SESSION_TYPES = {"http": ((10, 30), 1.001), "dns": ((1, 3), 1.0), "db": ((5, 15), 1.002), "iot": ((20, 50), 1.0001), "scan": ((30, 100), 1.005)}

def generate_session():
    src = random.choice(list(nodes.values()))
    if not src.peers: return []
    dst = random.choice(src.peers)
    
    stype = "http" # Egyszerűsített választás
    (min_f, max_f), drift = SESSION_TYPES[stype]
    num_flows = random.randint(min_f, max_f)
    
    flows = []
    z = src.latent.clone()
    
    # Session-szintű fix portok a konzisztencia végett
    s_port = random.choice(ROLE_PORTS[src.role])
    d_port = random.choice(ROLE_PORTS[dst.role])

    for i in range(num_flows):
        # Látens mozgás szigorú korlátok között
        z = z * src.trend + torch.randn_like(z) * 0.02
        z = torch.clamp(z, -3, 3) 
        
        flow = decode_latent(z)
        flow["Source IP"], flow["Destination IP"] = src.ip, dst.ip
        flow["Source Port"], flow["Destination Port"] = s_port, d_port
        
        # Trend és skálázás
        t_factor = (drift ** i) * src.activity
        flow["Flow Bytes/s"] *= t_factor
        flow["Flow Packets/s"] *= t_factor
        
        flows.append(flow)
    
    src.latent = z.detach()
    return flows

# =========================================================
# 12. RUN LOOP
# =========================================================
output_file = "generated_flows.csv"
print("\n[RUNNING] Generálás indítása...")

for _ in range(10): # Csak 10 session a teszthez
    session = generate_session()
    if not session: continue
    
    session_df = pd.DataFrame(session)
    write_header = not pd.io.common.file_exists(output_file)
    session_df.to_csv(output_file, mode='a', header=write_header, index=False)
    print(f"Session mentve: {len(session)} flow.")

print(f"\nKész! Az adatok a(z) {output_file} fájlba kerültek.")