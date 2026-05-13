import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler

# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv(
    r"C:\Users\bence\Desktop\édes istenem\Agentic-RAG-Orchestrated-Network-Slice-Management\Engine\flows.csv",
    sep=';'
)

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

# =========================================================
# 2. IP → SUBNET FEATURES (NEW)
# =========================================================

df["Src subnet"] = df["Src IP"].astype(str).apply(lambda x: ".".join(x.split(".")[:3]))
df["Dst subnet"] = df["Dst IP"].astype(str).apply(lambda x: ".".join(x.split(".")[:3]))

df = pd.get_dummies(df, columns=["Src subnet", "Dst subnet"])

# keep original IPs for generation later
src_ip_pool = df["Src IP"].values.copy()
dst_ip_pool = df["Dst IP"].values.copy()

# =========================================================
# 3. FEATURE SET
# =========================================================

base_features = [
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

subnet_features = [c for c in df.columns if "subnet_" in c]

feature_cols = base_features + subnet_features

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
# (UNCHANGED except input_dim)
# =========================================================

input_dim = X.shape[1]
latent_dim = 16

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
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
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
# 7. TRAIN
# =========================================================

model = FlowVAE()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def loss_fn(recon, x, mu, logvar):

    recon_loss = nn.functional.mse_loss(recon, x)

    kld = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return recon_loss + 0.05 * kld

epochs = 50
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
# 8. GENERATION
# =========================================================

model.eval()

N_SAMPLES = 5000
z = torch.randn(N_SAMPLES, latent_dim)

with torch.no_grad():
    gen = model.decode(z).numpy()

gen = scaler.inverse_transform(gen)
gen = np.nan_to_num(gen)

gen_df = pd.DataFrame(gen, columns=feature_cols)

# =========================================================
# 9. RESTORE ORIGINAL IPs (NEW)
# =========================================================

gen_df["Src IP"] = np.random.choice(src_ip_pool, size=len(gen_df))
gen_df["Dst IP"] = np.random.choice(dst_ip_pool, size=len(gen_df))

# =========================================================
# 10. POSTPROCESSING
# =========================================================

gen_df["Protocol"] = gen_df["Protocol"].round().clip(0, 255)

gen_df["Src Port"] = gen_df["Src Port"].clip(0, 65535).astype(int)
gen_df["Dst Port"] = gen_df["Dst Port"].clip(0, 65535).astype(int)

for col in log_cols:
    gen_df[col] = np.expm1(gen_df[col].clip(lower=0))

gen_df = gen_df.clip(lower=0)

# =========================================================
# 11. SAVE
# =========================================================

gen_df.to_csv("generated_flows.csv", index=False)

print(f"Generated {len(gen_df)} flows → generated_flows.csv")