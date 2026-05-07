import pandas as pd
import numpy as np
import random
import threading
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim

# ======================
# 1. LOAD + CLEAN
# ======================
df = pd.read_csv("flows.csv", sep=';')

df = df.rename(columns={
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
    "Dst Port": "Destination Port",
    "Flow Byts/s": "Flow Bytes/s",
    "Flow Pkts/s": "Flow Packets/s"
})

df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

# ======================
# 2. FEATURE LIST
# ======================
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

# ======================
# 3. PROTOCOL ENCODING
# ======================
df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

# ======================
# 4. LOG SCALE
# ======================
for col in feature_cols:
    df[col] = np.log1p(df[col])

# ======================
# 5. MATRIX
# ======================
X = df[feature_cols + proto_cols].astype(np.float32)

train_df, test_df = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

# ======================
# 6. NORMALIZE
# ======================
scaler = StandardScaler()

X_train = scaler.fit_transform(train_df.values)
X_train = np.nan_to_num(X_train)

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

        mu = self.mu(h)
        logvar = self.logvar(h)

        return mu, logvar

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

        recon = self.decode(z)

        return recon, mu, logvar

# ======================
# 8. MODEL
# ======================
model = VAE(input_dim, latent_dim)

# ======================
# 9. LOSS
# ======================
def loss_fn(recon_x, x, mu, logvar):

    recon_loss = nn.functional.mse_loss(recon_x, x)

    logvar = torch.clamp(logvar, -10, 10)

    kld = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return recon_loss + kld

optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======================
# 10. TRAIN
# ======================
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

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

# ======================
# 11. RANDOM IP POOL
# ======================
def random_ip():

    return ".".join([
        str(random.randint(10, 120)),
        str(random.randint(0, 255)),
        str(random.randint(0, 255)),
        str(random.randint(1, 254))
    ])

ip_pool = [random_ip() for _ in range(5000)]

# ======================
# 12. CONTROL THREAD
# ======================
class State:

    def __init__(self):
        self.running = True

def control(state):

    while state.running:

        if input() == "q":

            state.running = False

            print("\nStopping...")

# ======================
# 13. DECODE LATENT
# ======================
def decode_latent(z):

    with torch.no_grad():

        out = model.decode(z).cpu().numpy()

    out = scaler.inverse_transform(out)

    out = np.nan_to_num(out)

    df_out = pd.DataFrame(
        out,
        columns=X.columns
    )

    # ======================
    # PROTOCOL
    # ======================
    proto_values = df_out[proto_cols].iloc[0].values

    proto_idx = np.argmax(proto_values)

    proto_num = int(
        proto_cols[proto_idx].replace("Protocol_", "")
    )

    if proto_num == 6:
        protocol = "TCP"

    elif proto_num == 17:
        protocol = "UDP"

    else:
        protocol = "Other"

    df_out = df_out.drop(columns=proto_cols)

    df_out["Protocol"] = protocol

    # ======================
    # REVERSE LOG SCALE
    # ======================
    for col in feature_cols:

        df_out[col] = np.expm1(df_out[col])

        df_out[col] = df_out[col].clip(lower=0)

    # ======================
    # PORT FIX
    # ======================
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

# ======================
# 14. SESSION GENERATOR
# ======================
def generate_session():

    src_ip = random.choice(ip_pool)
    dst_ip = random.choice(ip_pool)

    num_flows = random.randint(10, 40)

    flows = []

    # ======================
    # LATENT AR(1)
    # ======================

    
    phi = 0.97

    
    eps_scale = 0.08

   
    z = torch.randn(1, latent_dim)

    # ======================
    # FIXED SESSION PROTOCOL
    # ======================
    first_flow = decode_latent(z)

    session_protocol = first_flow["Protocol"]

    # ======================
    # GENERATE FLOWS
    # ======================
    for i in range(num_flows):

        eps = torch.randn(1, latent_dim) * eps_scale

        
        z = phi * z + eps

        flow = decode_latent(z)

        
        flow["Protocol"] = session_protocol

        
        flow["Source IP"] = src_ip
        flow["Destination IP"] = dst_ip

        
        drift = 1 + (i * 0.01)

        flow["Flow Bytes/s"] *= drift
        flow["Flow Packets/s"] *= drift

        # ======================
        # CLEANUP
        # ======================
        for col in feature_cols:

            if np.isnan(flow[col]) or np.isinf(flow[col]):
                flow[col] = 0

        flows.append(flow)

    return flows

# ======================
# 15. RUN LOOP
# ======================
state = State()

threading.Thread(
    target=control,
    args=(state,),
    daemon=True
).start()

print("\n[RUNNING] Latent AR Session Generator")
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

        time.sleep(0.2)