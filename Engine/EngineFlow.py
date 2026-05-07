import pandas as pd
import numpy as np
import random
import threading
import time
from collections import defaultdict

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder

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
# 4. ROLE ENCODING (CVAE CONDITION)
# =========================================================

roles = ["client", "web_server", "db_server", "dns_server", "iot", "scanner"]
role_encoder = OneHotEncoder(sparse_output=False)
role_encoder.fit(np.array(roles).reshape(-1, 1))

def encode_role(role):
    return role_encoder.transform(np.array([[role]])).astype(np.float32)[0]

# =========================================================
# 5. LOG SCALE
# =========================================================

for col in feature_cols:
    df[col] = np.log1p(df[col])

# =========================================================
# 6. MATRIX
# =========================================================

X = df[feature_cols + proto_cols].astype(np.float32)

train_df, _ = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

# =========================================================
# 7. NORMALIZATION
# =========================================================

scaler = StandardScaler()
X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train)
X_train = torch.tensor(X_train, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 16
condition_dim = len(roles) * 2  # src_role + dst_role

# =========================================================
# 8. CONDITIONAL VAE
# =========================================================

class ConditionalTemporalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, condition_dim):
        super().__init__()

        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        # ---------------- ENCODER ----------------
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + condition_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)

        # ---------------- TEMPORAL MODEL ----------------
        self.gru = nn.GRU(
            input_size=latent_dim,
            hidden_size=latent_dim,
            batch_first=True
        )

        # ---------------- DECODER ----------------
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + condition_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    # ---------------- ENCODE ----------------
    def encode(self, x, cond):
        x_cond = torch.cat([x, cond], dim=1)
        h = self.encoder(x_cond)
        mu = self.mu(h)
        logvar = self.logvar(h)
        return mu, logvar

    # ---------------- REPARAMETERIZE ----------------
    def reparameterize(self, mu, logvar):
        logvar = torch.clamp(logvar, -10, 10)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    # ---------------- TEMPORAL STEP ----------------
    def temporal_step(self, z, hidden=None):
        z = z.unsqueeze(1)
        out, hidden = self.gru(z, hidden)
        return out.squeeze(1), hidden

    # ---------------- DECODE ----------------
    def decode(self, z, cond):
        z_cond = torch.cat([z, cond], dim=1)
        return self.decoder(z_cond)

    # ---------------- FORWARD ----------------
    def forward(self, x, cond):
        mu, logvar = self.encode(x, cond)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, cond)
        return recon, mu, logvar

# =========================================================
# 9. INIT MODEL
# =========================================================

model = ConditionalTemporalVAE(input_dim, latent_dim, condition_dim)

# =========================================================
# 10. LOSS
# =========================================================

def loss_fn(recon_x, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon_x, x)
    logvar = torch.clamp(logvar, -10, 10)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + 0.05 * kld

# =========================================================
# 11. OPTIMIZER
# =========================================================

optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================================================
# 12. TRAIN LOOP
# =========================================================

epochs = 120
batch_size = 64

# For CVAE, we need dummy conditions during training; we can use "client" as default for both src+dst
dummy_cond = torch.tensor(np.tile(encode_role("client"), 2), dtype=torch.float32).unsqueeze(0).repeat(X_train.size(0),1)

for epoch in range(epochs):
    model.train()
    perm = torch.randperm(X_train.size(0))
    total_loss = 0
    for i in range(0, X_train.size(0), batch_size):
        batch = X_train[perm[i:i+batch_size]]
        cond_batch = dummy_cond[perm[i:i+batch_size]]
        optimizer.zero_grad()
        recon, mu, logvar = model(batch, cond_batch)
        loss = loss_fn(recon, batch, mu, logvar)
        if torch.isnan(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# =========================================================
# 13. ROLE / COMM RULES / NODE CREATION ETC.
# All your previous code remains unchanged from here on...
# Just update decode_latent to accept src_role + dst_role

def decode_latent(z, src_role, dst_role):
    cond = torch.tensor(
        np.concatenate([encode_role(src_role), encode_role(dst_role)]),
        dtype=torch.float32
    ).unsqueeze(0)
    with torch.no_grad():
        out = model.decode(z, cond).cpu().numpy()
    out = scaler.inverse_transform(out)
    out = np.nan_to_num(out)
    df_out = pd.DataFrame(out, columns=X.columns)

    # ---------------- PROTOCOL ----------------
    proto_values = df_out[proto_cols].iloc[0].values
    proto_idx = np.argmax(proto_values)
    proto_num = int(proto_cols[proto_idx].replace("Protocol_", ""))
    if proto_num == 6:
        protocol = "TCP"
    elif proto_num == 17:
        protocol = "UDP"
    else:
        protocol = "Other"

    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol

    # ---------------- INVERSE LOG ----------------
    for col in feature_cols:
        df_out[col] = np.expm1(df_out[col])
        df_out[col] = df_out[col].clip(lower=0)

    # ---------------- CLEANUP ----------------
    df_out["Source Port"] = df_out["Source Port"].clip(0, 65535).astype(int)
    df_out["Destination Port"] = df_out["Destination Port"].clip(0, 65535).astype(int)

    return df_out.iloc[0]

# =========================================================
# 12. ROLE MODEL
# =========================================================

ROLE_PORTS = {

    "client": [443, 80],

    "web_server": [
        80,
        443,
        8080
    ],

    "db_server": [
        3306,
        5432
    ],

    "dns_server": [53],

    "iot": [
        1883,
        8883
    ],

    "scanner": [
        22,
        80,
        443
    ]
}

COMM_RULES = {

    "client": [
        "web_server",
        "dns_server"
    ],

    "web_server": [
        "db_server",
        "dns_server"
    ],

    "db_server": [
        "web_server"
    ],

    "iot": [
        "web_server"
    ],

    "scanner": [
        "client",
        "web_server",
        "iot"
    ],

    "dns_server": [
        "client",
        "web_server"
    ]
}

ROLE_DISTRIBUTION = [

    ("client", 0.55),

    ("web_server", 0.15),

    ("db_server", 0.05),

    ("dns_server", 0.05),

    ("iot", 0.15),

    ("scanner", 0.05)
]

# =========================================================
# 13. ROLE SAMPLING
# =========================================================

def weighted_role():

    r = random.random()

    cumulative = 0

    for role, p in ROLE_DISTRIBUTION:

        cumulative += p

        if r <= cumulative:
            return role

    return "client"

# =========================================================
# 14. NODE OBJECT
# =========================================================

class Node:

    def __init__(self, ip, role):

        self.ip = ip

        self.role = role

        self.activity = random.uniform(
            0.5,
            2.0
        )

        self.latent = torch.randn(
            1,
            latent_dim
        )

        self.hidden = None

        self.peers = []

        # persistent long-term trend

        self.trend = random.uniform(
            0.997,
            1.003
        )

        # occasional bursts

        self.burst_prob = random.uniform(
            0.01,
            0.05
        )

# =========================================================
# 15. RANDOM IP
# =========================================================

def random_ip():

    return ".".join([

        str(random.randint(10, 120)),

        str(random.randint(0, 255)),

        str(random.randint(0, 255)),

        str(random.randint(1, 254))
    ])

# =========================================================
# 16. CREATE NODES
# =========================================================

nodes = {}

NUM_NODES = 2000

for _ in range(NUM_NODES):

    ip = random_ip()

    role = weighted_role()

    nodes[ip] = Node(ip, role)

# =========================================================
# 17. ROLE INDEX
# =========================================================

role_index = defaultdict(list)

for node in nodes.values():

    role_index[node.role].append(node)

# =========================================================
# 18. BUILD COMMUNICATION GRAPH
# =========================================================

for node in nodes.values():

    allowed = COMM_RULES[node.role]

    peers = []

    for target_role in allowed:

        candidates = role_index[target_role]

        if not candidates:
            continue

        sample_size = random.randint(2, 8)

        selected = random.sample(
            candidates,
            min(sample_size, len(candidates))
        )

        peers.extend(selected)

    node.peers = peers

# =========================================================
# 19. DECODE LATENT
# =========================================================

def decode_latent(z, src_role, dst_role):
    cond = torch.tensor(
        np.concatenate([encode_role(src_role), encode_role(dst_role)]),
        dtype=torch.float32
    ).unsqueeze(0)  # batch dim

    with torch.no_grad():
        out = model.decode(z, cond).cpu().numpy()

    out = scaler.inverse_transform(out)
    out = np.nan_to_num(out)

    df_out = pd.DataFrame(out, columns=X.columns)

    # ---------------- PROTOCOL ----------------
    proto_values = df_out[proto_cols].iloc[0].values
    proto_idx = np.argmax(proto_values)
    proto_num = int(proto_cols[proto_idx].replace("Protocol_", ""))
    if proto_num == 6:
        protocol = "TCP"
    elif proto_num == 17:
        protocol = "UDP"
    else:
        protocol = "Other"

    df_out = df_out.drop(columns=proto_cols)
    df_out["Protocol"] = protocol

    # ---------------- INVERSE LOG ----------------
    for col in feature_cols:
        df_out[col] = np.expm1(df_out[col])
        df_out[col] = df_out[col].clip(lower=0)

    # ---------------- CLEANUP ----------------
    df_out["Source Port"] = df_out["Source Port"].clip(0, 65535).astype(int)
    df_out["Destination Port"] = df_out["Destination Port"].clip(0, 65535).astype(int)

    return df_out.iloc[0]

# =========================================================
# 20. SESSION TYPES
# =========================================================

SESSION_TYPES = {

    "http": {
        "duration": (20, 80),
        "drift": 1.01
    },

    "dns": {
        "duration": (2, 6),
        "drift": 1.001
    },

    "db": {
        "duration": (10, 40),
        "drift": 1.005
    },

    "iot": {
        "duration": (30, 120),
        "drift": 1.0005
    },

    "scan": {
        "duration": (50, 250),
        "drift": 1.03
    }
}

# =========================================================
# 21. SESSION SELECTION
# =========================================================

def choose_session(src_role, dst_role):

    if src_role == "client" and dst_role == "web_server":
        return "http"

    if dst_role == "dns_server":
        return "dns"

    if dst_role == "db_server":
        return "db"

    if src_role == "iot":
        return "iot"

    if src_role == "scanner":
        return "scan"

    return "http"

# =========================================================
# 22. GENERATE SESSION
# =========================================================

def generate_session():

    src = random.choice(
        list(nodes.values())
    )

    if not src.peers:
        return []

    dst = random.choice(src.peers)

    session_type = choose_session(
        src.role,
        dst.role
    )

    config = SESSION_TYPES[session_type]

    num_flows = random.randint(
        config["duration"][0],
        config["duration"][1]
    )

    drift = config["drift"]

    flows = []

    # persistent latent state

    z = src.latent.clone()

    hidden = src.hidden

    for i in range(num_flows):

        # =================================================
        # STRUCTURED TEMPORAL EVOLUTION
        # =================================================

        eps_scale = 0.02

        # bursty behavior

        if random.random() < src.burst_prob:
            eps_scale *= 10

        eps = (
            torch.randn(1, latent_dim)
            * eps_scale
        )

        # autoregressive drift

        z = z * src.trend + eps

        # GRU temporal dynamics

        with torch.no_grad():

            z, hidden = model.temporal_step(
                z,
                hidden
            )

        # =================================================
        # DECODE FLOW
        # =================================================

        flow = decode_latent(z, src.role, dst.role)

        # =================================================
        # TOPOLOGY
        # =================================================

        flow["Source IP"] = src.ip
        flow["Destination IP"] = dst.ip

        # =================================================
        # ROLE-BASED PORTS
        # =================================================

        flow["Source Port"] = random.choice(
            ROLE_PORTS[src.role]
        )

        flow["Destination Port"] = random.choice(
            ROLE_PORTS[dst.role]
        )

        # =================================================
        # LONG TERM SESSION TREND
        # =================================================

        trend_factor = drift ** i

        flow["Flow Bytes/s"] *= trend_factor

        flow["Flow Packets/s"] *= trend_factor

        # =================================================
        # PERIODIC SESSION STRUCTURE
        # =================================================

        wave = 1 + (
            np.sin(i / 8) * 0.15
        )

        flow["Flow Duration"] *= wave

        flow["Active Mean"] *= wave

        # =================================================
        # ACTIVITY SCALING
        # =================================================

        activity = src.activity

        flow["Flow Bytes/s"] *= activity

        flow["Flow Packets/s"] *= activity

        # =================================================
        # CLEANUP
        # =================================================

        for col in feature_cols:

            if np.isnan(flow[col]):
                flow[col] = 0

            if np.isinf(flow[col]):
                flow[col] = 0

        flows.append(flow)

    # =====================================================
    # SAVE PERSISTENT STATE
    # =====================================================

    src.latent = z.detach()

    src.hidden = hidden.detach()

    return flows

# =========================================================
# 23. CONTROL THREAD
# =========================================================

class State:

    def __init__(self):

        self.running = True

def control(state):

    while state.running:

        if input() == "q":

            state.running = False

            print("Stopping...")

# =========================================================
# 24. RUN LOOP
# =========================================================

state = State()

threading.Thread(
    target=control,
    args=(state,),
    daemon=True
).start()

print("\n[RUNNING] Structured temporal network generator")
print("[CONTROL] press 'q' + Enter\n")

output_file = "generated_flows.csv"

while state.running:

    session = generate_session()

    for flow in session:

        print(flow)

        df_out = pd.DataFrame([flow])

        write_header = not pd.io.common.file_exists(
            output_file
        )

        df_out.to_csv(
            output_file,
            mode='a',
            header=write_header,
            index=False
        )

        time.sleep(0.05)
