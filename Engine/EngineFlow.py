import pandas as pd
import numpy as np
import random
import threading
import time
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# =========================================================
# 1. ADAT ELŐKÉSZÍTÉS
# =========================================================
df = pd.read_csv("flows.csv", sep=';')
df = df.rename(columns={
    "Src IP": "Source IP", "Dst IP": "Destination IP",
    "Src Port": "Source Port", "Dst Port": "Destination Port",
    "Flow Byts/s": "Flow Bytes/s", "Flow Pkts/s": "Flow Packets/s"
})

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

feature_cols = [
    "Source Port", "Destination Port", "Flow Duration",
    "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Bwd IAT Mean", "Bwd IAT Std",
    "Active Mean", "Active Std", "Idle Mean", "Idle Std"
]

df = pd.get_dummies(df, columns=["Protocol"])
proto_cols = [c for c in df.columns if c.startswith("Protocol_")]

for col in feature_cols:
    df[col] = np.log1p(df[col])

X = df[feature_cols + proto_cols].astype(np.float32)

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

def create_sequences(data, seq_len=10):
    sequences = []
    for i in range(0, len(data) - seq_len, seq_len):
        sequences.append(data[i : i + seq_len])
    return torch.tensor(np.array(sequences), dtype=torch.float32)

SEQ_LEN = 10
X_seq = create_sequences(X_scaled, SEQ_LEN)
X_train, _ = train_test_split(X_seq, test_size=0.1, random_state=42)

# =========================================================
# 2. RECURRENT VAE MODELL
# =========================================================
class RecurrentVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, seq_len):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim

        self.enc_gru = nn.GRU(input_dim, 64, batch_first=True)
        self.mu = nn.Linear(64, latent_dim)
        self.logvar = nn.Linear(64, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, 64)
        self.dec_gru = nn.GRU(64, 64, batch_first=True)
        self.output_layer = nn.Sequential(
            nn.Linear(64, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x):
        _, h_n = self.enc_gru(x)
        h = h_n.squeeze(0)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = self.dec_fc(z).unsqueeze(1)
        h = h.repeat(1, self.seq_len, 1)
        out, _ = self.dec_gru(h)
        return self.output_layer(out)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

input_dim = X.shape[1]
latent_dim = 16
model = RecurrentVAE(input_dim, latent_dim, SEQ_LEN)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# =========================================================
# 3. TANÍTÁS
# =========================================================
epochs = 40 # Rövidített tanítás a teszteléshez
batch_size = 32
kl_weight = 0.005

print("Tanítás folyamatban...")
for epoch in range(epochs):
    model.train()
    for i in range(0, len(X_train), batch_size):
        batch = X_train[i:i+batch_size]
        optimizer.zero_grad()
        recon, mu, logvar = model(batch)
        loss = nn.functional.mse_loss(recon, batch) + kl_weight * (-0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp()))
        loss.backward()
        optimizer.step()
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1} kész.")

# =========================================================
# 4. KONTROLL ÉS GENERÁLÁS FÜGGVÉNYEK
# =========================================================
class GeneratorState:
    def __init__(self):
        self.running = True

def control_thread(state):
    while state.running:
        cmd = input()
        if cmd.lower() == 'q':
            state.running = False
            print("\nLeállítás folyamatban... Kérlek várj.")

def decode_sequence(recon_seq):
    recon_seq = recon_seq.detach().cpu().numpy()
    orig_data = scaler.inverse_transform(recon_seq)
    results = []
    for row in orig_data:
        proto_part = row[len(feature_cols):]
        proto_idx = np.argmax(proto_part)
        protocol = proto_cols[proto_idx].replace("Protocol_", "")
        feats = np.expm1(row[:len(feature_cols)])
        flow_dict = dict(zip(feature_cols, feats))
        flow_dict["Protocol"] = "TCP" if protocol == "6" else "UDP" if protocol == "17" else "Other"
        results.append(flow_dict)
    return results

# =========================================================
# 5. FŐ FUTTATÓ CIKLUS
# =========================================================
state = GeneratorState()
threading.Thread(target=control_thread, args=(state,), daemon=True).start()

output_file = "generated_flows_improved.csv"
nodes = ["10.0.0.1", "10.0.0.2", "192.168.1.5", "172.16.0.10"]

print(f"\n[RUNNING] Generálás indult -> {output_file}")
print("[CONTROL] Nyomj 'q' + Enter-t a megállításhoz\n")

model.eval()
while state.running:
    with torch.no_grad():
        z = torch.randn(1, latent_dim)
        samples = model.decode(z).squeeze(0)
        flows = decode_sequence(samples)
        
        src, dst = random.sample(nodes, 2)
        
        for flow in flows:
            if not state.running: break
            
            flow["Source IP"] = src
            flow["Destination IP"] = dst
            
            # Konzolos kiírás (minden adatot kiír, mint a régi kódod)
            print(flow)
            
            df_out = pd.DataFrame([flow])
            write_header = not pd.io.common.file_exists(output_file)
            df_out.to_csv(output_file, mode='a', header=write_header, index=False)
            
            time.sleep(0.05) # Kis késleltetés, hogy olvasható legyen és ne egye meg a CPU-t

print("\nGenerálás sikeresen leállítva.")