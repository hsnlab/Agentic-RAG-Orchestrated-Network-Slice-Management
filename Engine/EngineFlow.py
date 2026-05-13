import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau
import keyboard  # Új import a billentyűzet figyeléséhez
import time

# =========================================================
# 1. NODE OSZTÁLY DEFINÍCIÓJA
# =========================================================
class Node:
    def __init__(self, ip, role):
        self.ip = ip
        self.role = role
        # Node-szintű szorzó: Ez segít a GNN-nek az R2 javításában
        self.base_activity = random.uniform(0.5, 5.0) 
        # Fix látens ujjlenyomat minden csomópontnak
        self.latent = torch.randn(1, 32) 
        self.peers = []

# =========================================================
# 2. VAE ARCHITEKTÚRA ÉS ADAT-ELŐKÉSZÍTÉS
# =========================================================
class RobustVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.mu = nn.Linear(64, latent_dim)
        self.logvar = nn.Linear(64, latent_dim)
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def decode(self, z):
        return self.decoder(z)

def prepare_data(df, feature_cols):
    df = df.copy()
    for col in feature_cols:
        # Biztonságos log-transzformáció az oszlopon
        df[col] = np.log1p(df[col].clip(lower=0))
    
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[feature_cols].values)
    return torch.tensor(x_scaled, dtype=torch.float32), scaler

# =========================================================
# 3. TANÍTÁSI ÉS HÁLÓZATI FÜGGVÉNYEK
# =========================================================
def train_vae(model, data, epochs=50, batch_size=64):
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(data.size(0))
        epoch_loss = 0
        for i in range(0, data.size(0), batch_size):
            batch = data[perm[i:i+batch_size]]
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            recon_loss = nn.functional.mse_loss(recon, batch, reduction='sum')
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            # Alacsony KLD súly a pontosabb rekonstrukcióért
            loss = (recon_loss + 0.001 * kld) / batch.size(0)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / (data.size(0)/batch_size)
        scheduler.step(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1} | Loss: {avg_loss:.6f}")

def create_network(num_nodes=500):
    nodes = {}
    roles = ["client", "web_server", "db_server", "iot", "dns_server"]
    for i in range(num_nodes):
        ip = f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}"
        while ip in nodes:
            ip = f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}"
        role = random.choice(roles)
        nodes[ip] = Node(ip, role)
    
    all_ips = list(nodes.keys())
    for ip, node in nodes.items():
        fan_out = random.randint(1, 5)
        target_ips = random.sample(all_ips, min(fan_out, len(all_ips)))
        for t_ip in target_ips:
            if t_ip != ip:
                node.peers.append(nodes[t_ip])
    print(f"[TOPOLOGY] {len(nodes)} csomópont és kapcsolatok kész.")
    return nodes

# =========================================================
# 4. GENERÁLÁS (GNN-RE OPTIMALIZÁLVA)
# =========================================================
def generate_gnn_optimized_data(model, scaler, nodes, feature_cols, proto_cols):
    model.eval()
    generated_data = []
    role_port_map = {"web_server": 80, "db_server": 3306, "dns_server": 53}

    print("[GENERATING] Strukturált forgalom generálása...")
    with torch.no_grad():
        for ip, node in nodes.items():
            for peer in node.peers:
                # Minden kapcsolathoz több flow-t gyártunk
                num_flows = random.randint(2, 5)
                z_base = node.latent.clone()
                
                for _ in range(num_flows):
                    # Kicsi variancia a node alap-stílusán belül
                    z = z_base + torch.randn_like(z_base) * 0.02
                    recon = model.decode(z).cpu().numpy()
                    raw_features = scaler.inverse_transform(recon)
                    
                    flow = pd.Series(raw_features[0], index=feature_cols + proto_cols)
                    
                    # Log-visszaállítás és negatív értékek szűrése (Javított verzió)
                    for col in feature_cols:
                        flow[col] = np.maximum(0, np.expm1(flow[col]))
                    
                    # Topológiai és szerepkör jellemzők
                    flow["Source IP"] = node.ip
                    flow["Destination IP"] = peer.ip
                    flow["Source Port"] = role_port_map.get(node.role, random.randint(49152, 65535))
                    flow["Destination Port"] = role_port_map.get(peer.role, 443)
                    
                    # A GNN R2 kulcsa: Node-specifikus skálázás
                    flow["Flow Bytes/s"] *= node.base_activity
                    flow["Flow Packets/s"] *= node.base_activity
                    generated_data.append(flow)
                    
    return pd.DataFrame(generated_data)

# =========================================================
# 5. FŐPROGRAM INDÍTÁSA
# =========================================================
if __name__ == "__main__":
    feature_cols = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std"]
    proto_cols = []

    # 1. Tanítás (Ugyanaz, mint eddig)
    dummy_df = pd.DataFrame(np.random.rand(200, len(feature_cols)) * 100, columns=feature_cols)
    X_train_tensor, scaler_obj = prepare_data(dummy_df, feature_cols)
    
    latent_dim = 32
    vae_model = RobustVAE(len(feature_cols), latent_dim)
    train_vae(vae_model, X_train_tensor, epochs=20)

    # 2. Hálózat felépítése
    network = create_network(num_nodes=50) # Kisebb hálózat a folyamatos frissítéshez

    print("\n" + "="*50)
    print("FOLYAMATOS GENERÁLÁS ELINDULT!")
    print("Nyomd meg a 'q' billentyűt a leállításhoz és mentéshez.")
    print("="*50 + "\n")

    all_generated_flows = []
    running = True

    try:
        while running:
            # Egy kisebb adagot generálunk körönként
            batch_df = generate_gnn_optimized_data(vae_model, scaler_obj, network, feature_cols, proto_cols)
            all_generated_flows.append(batch_df)
            
            print(f"[INFO] Újabb {len(batch_df)} flow generálva. Összesen: {sum(len(d) for d in all_generated_flows)}")

            # Ellenőrizzük, megnyomták-e a 'q'-t
            if keyboard.is_pressed('q'):
                print("\n[STOP] 'q' megnyomva! Leállítás és mentés folyamatban...")
                running = False
            
            # Rövid szünet, hogy ne pörgesse túl a processzort és legyen idő érzékelni a billentyűt
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\n[STOP] Kézi megszakítás (Ctrl+C).")

    # 3. Összefűzés és Mentés
    if all_generated_flows:
        final_df = pd.concat(all_generated_flows, ignore_index=True)
        output_name = "gnn_infinite_traffic.csv"
        final_df.to_csv(output_name, index=False)
        print(f"\nSikeresen mentve: {output_name} ({len(final_df)} sor)")
    else:
        print("Nem generálódott adat.")