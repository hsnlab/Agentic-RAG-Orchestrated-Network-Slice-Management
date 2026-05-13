import pandas as pd
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.optim.lr_scheduler import ReduceLROnPlateau

# =========================================================
# 1. ADAT-ELŐKÉSZÍTÉS (Optimalizált Skálázás)
# =========================================================
# A log-transzformáció és a StandardScaler együttes használata 
# segít a neurális hálónak a konvergenciában.

def prepare_data(df, feature_cols):
    df = df.copy()
    # Log-transzformáció a kiugró értékek tompítására.
    for col in feature_cols:
        df[col] = np.log1p(df[col].clip(lower=0))
    
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(df[feature_cols].values)
    return torch.tensor(x_scaled, dtype=torch.float32), scaler

# =========================================================
# 2. FEJLETT VAE ARCHITEKTÚRA
# =========================================================
# LayerNorm hozzáadása a gradiensek stabilizálásához.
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

# =========================================================
# 3. KIFINOMULT TANÍTÁSI CIKLUS
# =========================================================
# A KLD súlyozása (beta) kritikus az R2 javításához.
def train_vae(model, data, epochs=100, batch_size=64):
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    # Tanulási sebesség csökkentése, ha a loss stagnál.
    scheduler = ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(data.size(0))
        epoch_loss = 0
        
        for i in range(0, data.size(0), batch_size):
            batch = data[perm[i:i+batch_size]]
            optimizer.zero_grad()
            
            recon, mu, logvar = model(batch)
            
            # Reconstruction Loss
            recon_loss = nn.functional.mse_loss(recon, batch, reduction='sum')
            # KL Divergence
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            
            # Súlyozás: A túl erős KLD "lebutítja" a modellt (R2 romlik).
            loss = (recon_loss + 0.001 * kld) / batch.size(0)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / (data.size(0)/batch_size)
        scheduler.step(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1} | Loss: {avg_loss:.6f} | LR: {optimizer.param_groups[0]['lr']}")

# =========================================================
# 4. GENERÁLÁSI STRATÉGIA A GNN JAVÍTÁSÁHOZ
# =========================================================

def generate_gnn_optimized_data(model, scaler, nodes, feature_cols, proto_cols):
    model.eval()
    generated_data = []

    # Szerepkörökhöz rendelt fix portok a strukturált tanuláshoz
    role_port_map = {
        "web_server": 80,
        "db_server": 3306,
        "dns_server": 53,
        "client": random.choice([443, 8080])
    }

    print("[GENERATING] Strukturált hálózati forgalom létrehozása...")

    with torch.no_grad():
        for ip, node in nodes.items():
            for peer in node.peers:
                # Session-önként több flow generálása a temporális stabilitásért
                num_flows = random.randint(5, 20)
                
                # A látens vektor a forrás node saját profiljából indul ki
                # Ez segít a GNN-nek azonosítani a csomópontot (Node Embedding)
                z = node.latent.clone()

                for i in range(num_flows):
                    # Kicsi, kontrollált mozgás a látens térben (Random Walk)
                    z += torch.randn_like(z) * 0.02
                    z = torch.clamp(z, -3, 3) # Stabilitás megőrzése

                    # Dekódolás és inverz skálázás
                    recon = model.decode(z).cpu().numpy()
                    raw_features = scaler.inverse_transform(recon)
                    
                    flow = pd.Series(raw_features[0], index=feature_cols + proto_cols)

                    # LOG-visszaállítás
                    for col in feature_cols:
                        flow[col] = np.expm1(flow[col]).clip(lower=0)

                    # --- GNN KRITIKUS JAVÍTÁSOK ---
                    
                    # 1. Topológiai konzisztencia
                    flow["Source IP"] = node.ip
                    flow["Destination IP"] = peer.ip
                    
                    # 2. Szerepkör alapú portok (Strukturális jelzés a GNN-nek)
                    flow["Source Port"] = role_port_map.get(node.role, random.randint(49152, 65535))
                    flow["Destination Port"] = role_port_map.get(peer.role, 443)

                    # 3. Node-szintű skálázás (Ez adja meg a GNN-nek az R2-t!)
                    # Minden IP-nek saját 'aktivitási szintje' van, amit a GNN meg tud tanulni.
                    flow["Flow Bytes/s"] *= node.base_activity
                    flow["Flow Packets/s"] *= node.base_activity

                    generated_data.append(flow)

    return pd.DataFrame(generated_data)

# =========================================================
# 5. FÉL-AUTOMATIKUS FUTTATÁS
# =========================================================

# 1. Hálózat felépítése (ha még nincs)
network_nodes = create_network(num_nodes=2000) #

# 2. Adatgenerálás az optimalizált logikával
final_df = generate_gnn_optimized_data(
    model, 
    scaler, 
    network_nodes, 
    feature_cols, 
    proto_cols
)

# 3. Mentés
final_df.to_csv("gnn_enhanced_traffic.csv", index=False)
print(f"Sikeres generálás: {len(final_df)} flow. Az R2 javulása várható!")