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

feature_cols = [
    "Source Port","Destination Port","Flow Duration",
    "Flow Bytes/s","Flow Packets/s","Flow IAT Mean",
    "Flow IAT Std","Bwd IAT Mean","Bwd IAT Std",
    "Active Mean","Active Std","Idle Mean","Idle Std"
]

df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

for col in feature_cols:
    df[col] = np.log1p(df[col])

X = df[feature_cols + proto_cols].astype(np.float32)
train_df, _ = train_test_split(X, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train)
X_train = torch.tensor(X_train, dtype=torch.float32)

input_dim = X_train.shape[1]
latent_dim = 16

# =========================================================
# 2. SEQUENCE-BASED VAE + GRU
# =========================================================

class TemporalVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU()
        )
        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)

        self.gru = nn.GRU(latent_dim, latent_dim, batch_first=True)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * torch.clamp(logvar, -10, 10))
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def temporal_step(self, z_seq, hidden=None):
        out, hidden = self.gru(z_seq, hidden)
        return out, hidden

    def forward(self, x_seq):
        # x_seq: (batch, seq_len, input_dim)
        batch, seq_len, _ = x_seq.shape
        mu_seq, logvar_seq, z_seq_list = [], [], []

        for t in range(seq_len):
            mu, logvar = self.encode(x_seq[:, t])
            z = self.reparameterize(mu, logvar)
            mu_seq.append(mu)
            logvar_seq.append(logvar)
            z_seq_list.append(z.unsqueeze(1))

        z_seq = torch.cat(z_seq_list, dim=1)
        z_gru, _ = self.temporal_step(z_seq)

        recon_list = []
        for t in range(seq_len):
            recon = self.decode(z_gru[:, t])
            recon_list.append(recon.unsqueeze(1))
        recon_seq = torch.cat(recon_list, dim=1)

        mu_seq = torch.stack(mu_seq, dim=1)
        logvar_seq = torch.stack(logvar_seq, dim=1)
        return recon_seq, mu_seq, logvar_seq

model = TemporalVAE(input_dim, latent_dim)

def loss_fn(recon_x, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon_x, x)
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + 0.05 * kld

optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================================================
# 3. NODE + SESSION GENERATOR
# =========================================================

ROLE_PORTS = {
    "client":[443,80],
    "web_server":[80,443,8080],
    "db_server":[3306,5432],
    "dns_server":[53],
    "iot":[1883,8883],
    "scanner":[22,80,443]
}

COMM_RULES = {
    "client":["web_server","dns_server"],
    "web_server":["db_server","dns_server"],
    "db_server":["web_server"],
    "iot":["web_server"],
    "scanner":["client","web_server","iot"],
    "dns_server":["client","web_server"]
}

ROLE_DISTRIBUTION = [
    ("client",0.55),("web_server",0.15),("db_server",0.05),
    ("dns_server",0.05),("iot",0.15),("scanner",0.05)
]

def weighted_role():
    r = random.random()
    cumulative = 0
    for role,p in ROLE_DISTRIBUTION:
        cumulative += p
        if r<=cumulative:
            return role
    return "client"

class Node:
    def __init__(self, ip, role):
        self.ip = ip
        self.role = role
        self.activity = random.uniform(0.5,2.0)
        self.latent = torch.randn(1, latent_dim)
        self.hidden = None
        self.peers = []
        self.trend = random.uniform(0.997,1.003)
        self.volatility = random.uniform(0.5,2.0)
        self.burst_prob = random.uniform(0.01,0.05)

def random_ip():
    return ".".join([str(random.randint(10,120)),str(random.randint(0,255)),
                     str(random.randint(0,255)),str(random.randint(1,254))])

nodes = {}
NUM_NODES = 2000
for _ in range(NUM_NODES):
    ip = random_ip()
    role = weighted_role()
    nodes[ip] = Node(ip,role)

# Build communication graph
role_index = defaultdict(list)
for node in nodes.values():
    role_index[node.role].append(node)
for node in nodes.values():
    allowed = COMM_RULES[node.role]
    peers=[]
    for target_role in allowed:
        candidates = role_index[target_role]
        if not candidates: continue
        sample_size=random.randint(2,8)
        selected=random.sample(candidates,min(sample_size,len(candidates)))
        peers.extend(selected)
    node.peers = peers

# =========================================================
# 4. SEQUENCE-BAZISÚ SESSION GENERÁTOR
# =========================================================

SESSION_TYPES = {
    "http":{"duration":(20,80),"drift":1.01},
    "dns":{"duration":(2,6),"drift":1.001},
    "db":{"duration":(10,40),"drift":1.005},
    "iot":{"duration":(30,120),"drift":1.0005},
    "scan":{"duration":(50,250),"drift":1.03}
}

def choose_session(src_role,dst_role):
    if src_role=="client" and dst_role=="web_server": return "http"
    if dst_role=="dns_server": return "dns"
    if dst_role=="db_server": return "db"
    if src_role=="iot": return "iot"
    if src_role=="scanner": return "scan"
    return "http"

def generate_session():
    src=random.choice(list(nodes.values()))
    if not src.peers: return []
    dst=random.choice(src.peers)
    session_type=choose_session(src.role,dst.role)
    config=SESSION_TYPES[session_type]
    num_flows=random.randint(config["duration"][0],config["duration"][1])
    drift=config["drift"]

    flows=[]
    z=src.latent.clone()
    hidden=src.hidden
    for i in range(num_flows):
        eps_scale = 0.02 * src.volatility
        if random.random()<src.burst_prob: eps_scale*=10
        eps=torch.randn(1,latent_dim)*eps_scale
        z=z*src.trend+eps

        with torch.no_grad():
            z, hidden = model.temporal_step(z.unsqueeze(1),hidden)
            z=z.squeeze(1)

        flow=model.decode(z)
        flow = flow.squeeze(1)
        flow = flow.detach().cpu().numpy() 
        flow=scaler.inverse_transform(flow)
        flow=np.nan_to_num(flow)
        df_out = pd.DataFrame(flow, columns=X.columns)

        # Protocol
        proto_values=df_out[proto_cols].iloc[0].values
        proto_idx=np.argmax(proto_values)
        proto_num=int(proto_cols[proto_idx].replace("Protocol_",""))
        df_out=df_out.drop(columns=proto_cols)
        df_out["Protocol"]="TCP" if proto_num==6 else "UDP" if proto_num==17 else "Other"

        # Inverse log
        for col in feature_cols: df_out[col]=np.expm1(df_out[col]).clip(0)
        df_out["Source IP"]=src.ip
        df_out["Destination IP"]=dst.ip
        df_out["Source Port"]=random.choice(ROLE_PORTS[src.role])
        df_out["Destination Port"]=random.choice(ROLE_PORTS[dst.role])
        flows.append(df_out.iloc[0])

    src.latent=z.detach()
    src.hidden=hidden.detach()
    return flows

# =========================================================
# 5. CONTROL THREAD
# =========================================================

class State:
    def __init__(self): self.running=True
def control(state):
    while state.running:
        if input()=="q": state.running=False; print("Stopping...")

state=State()
threading.Thread(target=control,args=(state,),daemon=True).start()
output_file="generated_flows.csv"

print("\n[RUNNING] Sequence-based temporal network generator")
print("[CONTROL] press 'q' + Enter\n")

while state.running:
    session=generate_session()
    for flow in session:
        print(flow)
        df_out=pd.DataFrame([flow])
        write_header=not pd.io.common.file_exists(output_file)
        df_out.to_csv(output_file,mode='a',header=write_header,index=False)
        time.sleep(0.05)