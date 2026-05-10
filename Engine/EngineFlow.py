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

df = pd.read_csv("flows.csv", sep=';')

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

# =========================================================
# 3. PROTOCOL ENCODING
# =========================================================

df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

# =========================================================
# 4. LOG SCALE
# =========================================================

for col in feature_cols:
    df[col] = np.log1p(df[col])

# =========================================================
# 5. MATRIX
# =========================================================

X = df[feature_cols + proto_cols].astype(np.float32)

train_df, _ = train_test_split(X, test_size=0.2, random_state=42)

# =========================================================
# 6. NORMALIZATION
# =========================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train)
X_train = torch.tensor(X_train, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 16

# =========================================================
# 7. VAE
# =========================================================

class TemporalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)
        self.gru = nn.GRU(input_size=latent_dim, hidden_size=latent_dim, batch_first=True)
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
        logvar = torch.clamp(logvar, -10, 10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def temporal_step(self, z, hidden=None):
        z = z.unsqueeze(1)
        out, hidden = self.gru(z, hidden)
        return out.squeeze(1), hidden

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

model = TemporalVAE(input_dim, latent_dim)

# =========================================================
# 8. LOSS + OPTIMIZER
# =========================================================

def loss_fn(recon_x, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon_x, x)
    logvar = torch.clamp(logvar, -10, 10)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + 0.05 * kld

optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================================================
# 9. TRAIN
# =========================================================

epochs = 80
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

# =========================================================
# 10. ROLE MODEL + PORTS
# =========================================================

ROLE_PORTS = {
    "client": [443, 80],
    "web_server": [80, 443, 8080],
    "db_server": [3306, 5432],
    "dns_server": [53],
    "iot": [1883, 8883],
    "scanner": [22, 80, 443]
}

COMM_RULES = {
    "client": ["web_server","dns_server"],
    "web_server": ["db_server","dns_server"],
    "db_server": ["web_server"],
    "iot": ["web_server"],
    "scanner": ["client","web_server","iot"],
    "dns_server": ["client","web_server"]
}

ROLE_DISTRIBUTION = [
    ("client", 0.55),
    ("web_server", 0.15),
    ("db_server", 0.05),
    ("dns_server", 0.05),
    ("iot", 0.15),
    ("scanner", 0.05)
]

TARGET_DEGREE = {
    "client": 6,
    "web_server": 8,
    "db_server": 4,
    "dns_server": 4,
    "iot": 5,
    "scanner": 6
}

def weighted_role():
    r = random.random()
    cumulative = 0
    for role, p in ROLE_DISTRIBUTION:
        cumulative += p
        if r <= cumulative:
            return role
    return "client"

# =========================================================
# 11. NODE OBJECT
# =========================================================

class Node:
    def __init__(self, ip, role):
        self.ip = ip
        self.role = role
        self.activity = random.uniform(0.5, 2.0)
        self.latent = torch.randn(1, latent_dim)
        self.hidden = None
        self.peers = set()
        self.trend = random.uniform(0.997, 1.003)
        self.burst_prob = random.uniform(0.01, 0.05)

def random_ip():
    return ".".join([
        str(random.randint(10, 120)),
        str(random.randint(0, 255)),
        str(random.randint(0, 255)),
        str(random.randint(1, 254))
    ])

# =========================================================
# 12. CREATE NODES
# =========================================================

nodes = {}
NUM_NODES = 2000
for _ in range(NUM_NODES):
    ip = random_ip()
    role = weighted_role()
    nodes[ip] = Node(ip, role)

role_index = defaultdict(list)
for node in nodes.values():
    role_index[node.role].append(node)

# =========================================================
# 13. BUILD SMALL-WORLD TOPOLOGY
# =========================================================

LOCAL_RADIUS = 3
SHORTCUT_PROB = 0.08
MAX_EXTRA_FACTOR = 1.5

# RESET PEERS
for node in nodes.values():
    node.peers = set()

# ROLE-SPECIFIC RINGS
for role, role_nodes in role_index.items():
    n = len(role_nodes)
    if n <= 1:
        continue
    random.shuffle(role_nodes)
    for i, node in enumerate(role_nodes):
        for j in range(1, LOCAL_RADIUS+1):
            neighbor = role_nodes[(i+j)%n]
            if neighbor == node:
                continue
            node.peers.add(neighbor)
            neighbor.peers.add(node)

# CROSS-ROLE CONNECTIONS
for node in nodes.values():
    allowed_roles = COMM_RULES[node.role]
    for target_role in allowed_roles:
        candidates = role_index[target_role]
        if not candidates:
            continue
        num_links = random.randint(1,3)
        selected = random.sample(candidates, min(num_links,len(candidates)))
        for peer in selected:
            if peer == node:
                continue
            node.peers.add(peer)
            peer.peers.add(node)

# SHORTCUT EDGES (SMALL-WORLD)
all_nodes = list(nodes.values())
for node in nodes.values():
    if random.random() < SHORTCUT_PROB:
        peer = random.choice(all_nodes)
        if peer == node:
            continue
        max_degree = TARGET_DEGREE[node.role]*MAX_EXTRA_FACTOR
        if len(node.peers) > max_degree:
            continue
        node.peers.add(peer)
        peer.peers.add(node)

# DEGREE TRIMMING
for node in nodes.values():
    max_degree = int(TARGET_DEGREE[node.role]*MAX_EXTRA_FACTOR)
    if len(node.peers) <= max_degree:
        continue
    peers = list(node.peers)
    random.shuffle(peers)
    remove_count = len(node.peers) - max_degree
    for peer in peers[:remove_count]:
        node.peers.discard(peer)
        peer.peers.discard(node)

degrees = [len(n.peers) for n in nodes.values()]
print(f"[GRAPH] Nodes: {len(nodes)}")
print(f"[GRAPH] Avg Degree: {np.mean(degrees):.2f}")
print(f"[GRAPH] Max Degree: {np.max(degrees)}")
print(f"[GRAPH] Min Degree: {np.min(degrees)}")

# =========================================================
# 14. DECODE LATENT (Ugyanaz mint korábban)
# =========================================================

def decode_latent(z):
    with torch.no_grad():
        out = model.decode(z).cpu().numpy()
    out = scaler.inverse_transform(out)
    out = np.nan_to_num(out)
    df_out = pd.DataFrame(out, columns=X.columns)
    proto_values = df_out[proto_cols].iloc[0].values
    proto_idx = np.argmax(proto_values)
    proto_num = int(proto_cols[proto_idx].replace("Protocol_",""))
    protocol = "TCP" if proto_num==6 else ("UDP" if proto_num==17 else "Other")
    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol
    for col in feature_cols:
        df_out[col] = np.expm1(df_out[col]).clip(lower=0)
    df_out["Source Port"] = df_out["Source Port"].clip(0,65535).astype(int)
    df_out["Destination Port"] = df_out["Destination Port"].clip(0,65535).astype(int)
    return df_out.iloc[0]

# =========================================================
# 15. SESSION TYPES & SELECTION
# =========================================================

SESSION_TYPES = {
    "http":{"duration":(20,80),"drift":1.01},
    "dns":{"duration":(2,6),"drift":1.001},
    "db":{"duration":(10,40),"drift":1.005},
    "iot":{"duration":(30,120),"drift":1.0005},
    "scan":{"duration":(50,250),"drift":1.03}
}

def choose_session(src_role,dst_role):
    if src_role=="client" and dst_role=="web_server":
        return "http"
    if dst_role=="dns_server":
        return "dns"
    if dst_role=="db_server":
        return "db"
    if src_role=="iot":
        return "iot"
    if src_role=="scanner":
        return "scan"
    return "http"

# =========================================================
# 16. GENERATE SESSION
# =========================================================

def generate_session():
    src = random.choice(list(nodes.values()))
    if not src.peers:
        return []
    dst = random.choice(list(src.peers))
    session_type = choose_session(src.role,dst.role)
    config = SESSION_TYPES[session_type]
    num_flows = random.randint(config["duration"][0], config["duration"][1])
    drift = config["drift"]
    flows = []
    z = src.latent.clone()
    hidden = src.hidden
    for i in range(num_flows):
        eps_scale = 0.02
        if random.random() < src.burst_prob:
            eps_scale *= 10
        eps = torch.randn(1, latent_dim) * eps_scale
        z = z * src.trend + eps
        with torch.no_grad():
            z, hidden = model.temporal_step(z, hidden)
        flow = decode_latent(z)
        flow["Source IP"] = src.ip
        flow["Destination IP"] = dst.ip
        flow["Source Port"] = random.choice(ROLE_PORTS[src.role])
        flow["Destination Port"] = random.choice(ROLE_PORTS[dst.role])
        trend_factor = drift**i
        flow["Flow Bytes/s"] *= trend_factor
        flow["Flow Packets/s"] *= trend_factor
        wave = 1 + (np.sin(i/8)*0.15)
        flow["Flow Duration"] *= wave
        flow["Active Mean"] *= wave
        activity = src.activity
        flow["Flow Bytes/s"] *= activity
        flow["Flow Packets/s"] *= activity
        for col in feature_cols:
            if np.isnan(flow[col]) or np.isinf(flow[col]):
                flow[col] = 0
        flows.append(flow)
    src.latent = z.detach()
    src.hidden = hidden.detach()
    return flows

# =========================================================
# 17. CONTROL THREAD
# =========================================================

class State:
    def __init__(self):
        self.running = True

def control(state):
    while state.running:
        if input() == "q":
            state.running = False
            print("Stopping...")

state = State()
threading.Thread(target=control, args=(state,), daemon=True).start()

print("\n[RUNNING] Structured temporal network generator")
print("[CONTROL] press 'q' + Enter\n")

output_file = "generated_flows.csv"

while state.running:
    session = generate_session()
    for flow in session:
        print(flow)
        df_out = pd.DataFrame([flow])
        write_header = not pd.io.common.file_exists(output_file)
        df_out.to_csv(output_file, mode='a', header=write_header, index=False)
        time.sleep(0.05)