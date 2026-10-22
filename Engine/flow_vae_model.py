"""
flow_vae_model.py
===================
The FlowVAE architecture, factored out so train_vae.py (which trains it)
and generate_flows.py (which loads a trained checkpoint and calls
.decode() on it) both import the SAME class definition instead of two
copies that could silently drift apart. This one matters more than the
other constants this pipeline mirrors across files (e.g. feature_cols
between EngineFlow.py and preprocessing.py) - torch's load_state_dict
requires the loading model's architecture to match the saved state_dict
exactly, so two independently-edited copies of this class would fail to
load (best case) or silently load into the wrong layers (worst case) the
moment one of them changed without the other.
"""

import torch
import torch.nn as nn


class FlowVAE(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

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
            nn.Linear(latent_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            # NOTE: final layer is Linear -> BatchNorm, with NO ReLU after
            # it. BatchNorm1d does NOT clip sign (only ReLU did) - it just
            # re-centers/re-scales via its own learnable affine params -
            # so keeping it here (with the ReLU dropped) preserves
            # negative-value coverage for this StandardScaler-normalized
            # target while keeping the last layer's output variance
            # explicitly calibrated during training. Without this
            # BatchNorm, output variance has no explicit calibration
            # mechanism and collapses toward the origin instead of
            # spreading to match the real long tail (visible directly in
            # the Flow IAT Mean/Std and Flow Duration histograms - real
            # data has substantial mass out to 10-60M+, synthetic data
            # piles up almost entirely near 0) - keep this BatchNorm.
            nn.Linear(128, input_dim),
            nn.BatchNorm1d(input_dim)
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
<<<<<<< HEAD
        return self.decode(z), mu, logvar
=======
        return self.decode(z), mu, logvar
>>>>>>> e5c8ac61dea2d1aa08758d07bc754c12d839642f
