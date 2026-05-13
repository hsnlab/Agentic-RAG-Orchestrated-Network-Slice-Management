# =========================================================
# GRAPH-AWARE TEMPORAL NETWORK FLOW GENERATOR
# =========================================================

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
# 1. LOAD DATA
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

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.fillna(0)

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

df = pd.get_dummies(
    df,
    columns=["Protocol"]
)

proto_cols = [

    c for c in df.columns
    if c.startswith("Protocol_")
]

# =========================================================
# 4. LOG SCALE
# =========================================================

for col in feature_cols:

    df[col] = np.log1p(

        df[col].clip(lower=0)
    )

# =========================================================
# 5. MATRIX
# =========================================================

X = df[
    feature_cols + proto_cols
].astype(np.float32)

train_df, _ = train_test_split(

    X,

    test_size=0.2,

    random_state=42
)

# =========================================================
# 6. NORMALIZATION
# =========================================================

scaler = StandardScaler()

X_train_np = scaler.fit_transform(
    train_df.values
)

X_train_np = np.nan_to_num(
    X_train_np
)

X_train = torch.tensor(

    X_train_np,

    dtype=torch.float32
)

# =========================================================
# 7. SEQUENCES
# =========================================================

SEQ_LEN = 8

sequences = []

for i in range(
    len(X_train_np) - SEQ_LEN
):

    sequences.append(
        X_train_np[i:i+SEQ_LEN]
    )

X_seq = torch.tensor(

    np.array(sequences),

    dtype=torch.float32
)

# =========================================================
# 8. MODEL
# =========================================================

input_dim = X_train.shape[1]

latent_dim = 64

# =========================================================
# 9. TEMPORAL VAE
# =========================================================

class TemporalVAE(nn.Module):

    def __init__(self, input_dim, latent_dim):

        super().__init__()

        # =================================================
        # ENCODER
        # =================================================

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU()
        )

        self.mu = nn.Linear(
            64,
            latent_dim
        )

        self.logvar = nn.Linear(
            64,
            latent_dim
        )

        # =================================================
        # TEMPORAL
        # =================================================

        self.gru = nn.GRU(

            input_size=latent_dim,

            hidden_size=latent_dim,

            num_layers=2,

            batch_first=True
        )

        # =================================================
        # DECODER
        # =================================================

        self.decoder = nn.Sequential(

            nn.Linear(latent_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 256),
            nn.ReLU(),

            nn.Linear(256, input_dim)
        )

    # =====================================================
    # ENCODE
    # =====================================================

    def encode(self, x):

        h = self.encoder(x)

        mu = self.mu(h)

        logvar = self.logvar(h)

        return mu, logvar

    # =====================================================
    # REPARAM
    # =====================================================

    def reparameterize(self, mu, logvar):

        logvar = torch.clamp(
            logvar,
            -8,
            8
        )

        std = torch.exp(
            0.5 * logvar
        )

        eps = torch.randn_like(std)

        return mu + eps * std

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x_seq):

        B, T, F = x_seq.shape

        z_seq = []

        mu_seq = []

        logvar_seq = []

        for t in range(T):

            x_t = x_seq[:, t]

            mu, logvar = self.encode(x_t)

            z = self.reparameterize(
                mu,
                logvar
            )

            z_seq.append(z)

            mu_seq.append(mu)

            logvar_seq.append(logvar)

        z_seq = torch.stack(
            z_seq,
            dim=1
        )

        mu_seq = torch.stack(
            mu_seq,
            dim=1
        )

        logvar_seq = torch.stack(
            logvar_seq,
            dim=1
        )

        # =============================================
        # TEMPORAL
        # =============================================

        z_temporal, _ = self.gru(z_seq)

        # =============================================
        # DECODE
        # =============================================

        recon_seq = []

        for t in range(T):

            recon = self.decoder(
                z_temporal[:, t]
            )

            recon_seq.append(recon)

        recon_seq = torch.stack(
            recon_seq,
            dim=1
        )

        return (
            recon_seq,
            mu_seq,
            logvar_seq
        )

    # =====================================================
    # TEMPORAL STEP
    # =====================================================

    def temporal_step(
        self,
        z,
        hidden=None
    ):

        z = z.unsqueeze(1)

        out, hidden = self.gru(
            z,
            hidden
        )

        return (
            out.squeeze(1),
            hidden
        )

    # =====================================================
    # DECODE LATENT
    # =====================================================

    def decode_latent(self, z):

        return self.decoder(z)

# =========================================================
# 10. INIT MODEL
# =========================================================

model = TemporalVAE(
    input_dim,
    latent_dim
)

# =========================================================
# 11. LOSS
# =========================================================

def loss_fn(
    recon_x,
    x,
    mu,
    logvar,
    beta=0.1
):

    recon_loss = nn.functional.mse_loss(

        recon_x,
        x,
        reduction='mean'
    )

    kld = -0.5 * torch.mean(

        1
        + logvar
        - mu.pow(2)
        - logvar.exp()
    )

    return recon_loss + beta * kld

# =========================================================
# 12. OPTIMIZER
# =========================================================

optimizer = optim.Adam(

    model.parameters(),

    lr=0.0005
)

# =========================================================
# 13. TRAIN
# =========================================================

epochs = 50

batch_size = 64

print("\n[TRAINING]\n")

for epoch in range(epochs):

    model.train()

    perm = torch.randperm(
        X_seq.size(0)
    )

    total_loss = 0

    for i in range(

        0,
        X_seq.size(0),
        batch_size
    ):

        idx = perm[i:i+batch_size]

        batch = X_seq[idx]

        optimizer.zero_grad()

        recon, mu, logvar = model(batch)

        loss = loss_fn(

            recon,
            batch,
            mu,
            logvar
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1} "
        f"Loss: {total_loss:.4f}"
    )

# =========================================================
# 14. ROLE CONFIG
# =========================================================

ROLE_PORTS = {

    "client": [80, 443],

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

ROLE_FACTOR = {

    "client": 1.0,

    "web_server": 5.0,

    "db_server": 8.0,

    "dns_server": 3.0,

    "iot": 0.7,

    "scanner": 2.0
}

COMM_RULES = {

    "client": [
        "web_server",
        "dns_server"
    ],

    "web_server": [
        "client",
        "db_server"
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
        "client"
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

ROLE_CONNECTIONS = {

    "client": (5, 12),

    "web_server": (10, 25),

    "db_server": (4, 10),

    "dns_server": (20, 40),

    "iot": (2, 6),

    "scanner": (20, 60)
}

# =========================================================
# 15. ROLE LATENT CENTERS
# =========================================================

ROLE_CENTERS = {

    role: torch.randn(
        1,
        latent_dim
    ) * 2

    for role in ROLE_PORTS
}

# =========================================================
# 16. ROLE SAMPLER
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
# 17. NODE
# =========================================================

class Node:

    def __init__(
        self,
        ip,
        role
    ):

        self.ip = ip

        self.role = role

        self.activity = random.uniform(
            0.5,
            2.5
        )

        self.latent = (

            ROLE_CENTERS[role]

            + torch.randn(
                1,
                latent_dim
            ) * 0.3
        )

        self.hidden = None

        self.peers = []

# =========================================================
# 18. RANDOM IP
# =========================================================

def random_ip():

    return ".".join([

        str(random.randint(10, 120)),
        str(random.randint(0, 255)),
        str(random.randint(0, 255)),
        str(random.randint(1, 254))
    ])

# =========================================================
# 19. CREATE NODES
# =========================================================

nodes = {}

NUM_NODES = 2000

for _ in range(NUM_NODES):

    ip = random_ip()

    role = weighted_role()

    nodes[ip] = Node(
        ip,
        role
    )

# =========================================================
# 20. ROLE INDEX
# =========================================================

role_index = defaultdict(list)

for node in nodes.values():

    role_index[node.role].append(
        node
    )

# =========================================================
# 21. BUILD GRAPH
# =========================================================

for node in nodes.values():

    allowed = COMM_RULES[node.role]

    for target_role in allowed:

        candidates = role_index[
            target_role
        ]

        if not candidates:
            continue

        min_conn, max_conn = ROLE_CONNECTIONS[
            node.role
        ]

        sample_size = random.randint(
            min_conn,
            max_conn
        )

        selected = random.sample(

            candidates,

            min(
                sample_size,
                len(candidates)
            )
        )

        for peer in selected:

            if peer.ip == node.ip:
                continue

            if peer not in node.peers:

                node.peers.append(peer)

# =========================================================
# 22. DECODE LATENT
# =========================================================

def decode_latent(z):

    with torch.no_grad():

        out = model.decode_latent(
            z
        ).cpu().numpy()

    out = scaler.inverse_transform(out)

    out = np.nan_to_num(out)

    df_out = pd.DataFrame(

        out,

        columns=X.columns
    )

    # =====================================================
    # PROTOCOL
    # =====================================================

    proto_values = df_out[
        proto_cols
    ].iloc[0].values

    proto_idx = np.argmax(
        proto_values
    )

    proto_num = int(

        proto_cols[proto_idx]
        .replace("Protocol_", "")
    )

    if proto_num == 6:

        protocol = "TCP"

    elif proto_num == 17:

        protocol = "UDP"

    else:

        protocol = "Other"

    df_out = df_out.drop(
        columns=proto_cols
    )

    df_out["Protocol"] = protocol

    # =====================================================
    # INVERSE LOG
    # =====================================================

    for col in feature_cols:

        df_out[col] = np.expm1(
            df_out[col]
        )

        df_out[col] = df_out[col].clip(
            lower=0
        )

    # =====================================================
    # CLEANUP
    # =====================================================

    df_out["Source Port"] = (

        df_out["Source Port"]

        .clip(0, 65535)

        .astype(int)
    )

    df_out["Destination Port"] = (

        df_out["Destination Port"]

        .clip(0, 65535)

        .astype(int)
    )

    return df_out.iloc[0]

# =========================================================
# 23. SESSION TYPE
# =========================================================

def choose_session(
    src_role,
    dst_role
):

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
# 24. GENERATE SESSION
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

    num_flows = random.randint(
        20,
        80
    )

    flows = []

    z = src.latent.clone()

    hidden = src.hidden

    peer_latent = dst.latent

    # =====================================================
    # FIXED SESSION PORTS
    # =====================================================

    src_port = random.choice(
        ROLE_PORTS[src.role]
    )

    dst_port = random.choice(
        ROLE_PORTS[dst.role]
    )

    for i in range(num_flows):

        # =================================================
        # GRAPH-AWARE LATENT
        # =================================================

        z = (

            0.6 * z

            + 0.4 * peer_latent

            + torch.randn_like(z) * 0.01
        )

        z = torch.clamp(
            z,
            -4,
            4
        )

        # =================================================
        # TEMPORAL
        # =================================================

        with torch.no_grad():

            z, hidden = model.temporal_step(
                z,
                hidden
            )

        # =================================================
        # DECODE
        # =================================================

        flow = decode_latent(z)

        # =================================================
        # GRAPH FEATURES
        # =================================================

        src_degree = len(src.peers)

        dst_degree = len(dst.peers)

        neighbor_activity = np.mean([

            p.activity

            for p in src.peers

        ]) if src.peers else 0

        neighbor_degree = np.mean([

            len(p.peers)

            for p in src.peers

        ]) if src.peers else 0

        role_factor = ROLE_FACTOR[
            src.role
        ]

        temporal_wave = (

            np.sin(i / 8) * 300
        )

        # =================================================
        # GRAPH-DERIVED TARGET
        # =================================================

        base_bytes = (

            2000 * role_factor

            + 400 * src.activity

            + 300 * neighbor_activity

            + 25 * src_degree

            + 10 * neighbor_degree

            + temporal_wave

            + np.random.normal(0, 100)
        )

        base_packets = (

            200 * role_factor

            + 50 * src.activity

            + 40 * neighbor_activity

            + 3 * src_degree

            + np.random.normal(0, 10)
        )

        # =================================================
        # ASSIGN TARGETS
        # =================================================

        flow["Flow Bytes/s"] = max(
            base_bytes,
            1
        )

        flow["Flow Packets/s"] = max(
            base_packets,
            1
        )

        # =================================================
        # IPS
        # =================================================

        flow["Source IP"] = src.ip

        flow["Destination IP"] = dst.ip

        # =================================================
        # PORTS
        # =================================================

        flow["Source Port"] = src_port

        flow["Destination Port"] = dst_port

        # =================================================
        # PERIODIC SESSION STRUCTURE
        # =================================================

        wave = 1 + (
            np.sin(i / 5) * 0.15
        )

        flow["Flow Duration"] *= wave

        flow["Active Mean"] *= wave

        # =================================================
        # CLEANUP
        # =================================================

        for col in feature_cols:

            if np.isnan(flow[col]):
                flow[col] = 0

            if np.isinf(flow[col]):
                flow[col] = 0

        flows.append(flow)

    src.latent = z.detach()

    if hidden is not None:

        src.hidden = hidden.detach()

    return flows

# =========================================================
# 25. CONTROL THREAD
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
# 26. RUN LOOP
# =========================================================

state = State()

threading.Thread(

    target=control,

    args=(state,),

    daemon=True

).start()

print("\n[RUNNING]")
print("[CONTROL] q + Enter\n")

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

        time.sleep(0.02)