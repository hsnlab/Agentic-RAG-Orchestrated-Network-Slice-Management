#flow_2026_07_23_12_26
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import threading
import time
from datetime import datetime, UTC
from pathlib import Path
from dotenv import load_dotenv

from sklearn.preprocessing import StandardScaler
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS

# =========================================================
# 0. PATHS & ENV
# =========================================================
# This file lives in <project_root>/Engine/EngineFlow.py, and the .env
# file lives in <project_root>/.env, so resolve both relative to this
# file's own location instead of hardcoding an absolute path. This makes
# the script work regardless of the current working directory it's run
# from, and regardless of whose machine/OS it's run on.
BASE_DIR = Path(__file__).resolve().parent          # .../Engine
PROJECT_ROOT = BASE_DIR.parent                       # project root (one level up)

load_dotenv(PROJECT_ROOT / ".env")

INFLUX_URL = os.getenv("INFLUX_URL", "http://localhost:8086")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
INFLUX_ORG = os.getenv("INFLUX_ORG", "home")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET", "timestamp")

if not INFLUX_TOKEN:
    raise RuntimeError(
        "INFLUX_TOKEN is not set. Add it to your .env file at the "
        "project root (see .env.example)."
    )


class InfluxWriter:
    
    def __init__(self):
        self.bucket = INFLUX_BUCKET
        self.org = INFLUX_ORG
        self.client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=self.org)
        self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
        self.measurement_name = (
        f"flow_{datetime.now().strftime('%Y_%m_%d_%H_%M')}"
        )

    def save_flows(self, row):
        point = (
        Point(self.measurement_name)
            .tag("src_ip", row["Src IP"])
            .tag("dst_ip", row["Dst IP"])
            .tag("protocol", str(row["Protocol"]))
            # Slice provenance for this flow's Src IP - see section 1b
            # above (IP_SLICE_MAP / slice_for_ip()). This is the FINAL
            # slice value itself (one of SLICE_CLASSES, or "Unknown"), NOT
            # a device-label string - deliberately tagged "slice", not
            # "label", so it's never mistaken for slice_labeling.py's
            # DEVICE_LABEL_COLUMN input. Feeding this back in as "Label"
            # would be wrong: label_slices() re-derives a slice from
            # Label via keyword-matching/clustering rather than trusting
            # it verbatim, so a Label value of "eMBB" could get
            # reassigned to a different slice by that process. This tag
            # is meant to be read back as the "Slice" column directly
            # (see preprocessing.preprocess_df's SLICE_COLUMN passthrough)
            # and trusted as-is, bypassing label_slices() entirely for
            # rows that already carry it. Written as a tag (not a field)
            # since it's a low-cardinality categorical value used for
            # filtering/grouping, matching src_ip/dst_ip/protocol.
            .tag("slice", row.get("Slice", UNKNOWN_SLICE))

            .field("flow_duration", float(row["Flow Duration"]))
            .field("flow_bytes_per_sec", float(row["Flow Byts/s"]))
            .field("flow_packets_per_sec", float(row["Flow Pkts/s"]))

            .field("flow_iat_mean", float(row["Flow IAT Mean"]))
            .field("flow_iat_std", float(row["Flow IAT Std"]))

            .field("fwd_iat_mean", float(row["Fwd IAT Mean"]))
            .field("fwd_iat_std", float(row["Fwd IAT Std"]))

            .field("bwd_iat_mean", float(row["Bwd IAT Mean"]))
            .field("bwd_iat_std", float(row["Bwd IAT Std"]))

            .field("flow_active_mean", float(row["Active Mean"]))
            .field("flow_active_std", float(row["Active Std"]))

            .field("flow_idle_mean", float(row["Idle Mean"]))
            .field("flow_idle_std", float(row["Idle Std"]))

            # New GNN prediction targets (see preprocessing.TARGET_COLUMNS -
            # the model now predicts these 5 in addition to Flow IAT
            # Mean/Std above, not "Flow Bytes/s" anymore). Field names are
            # the literal snake_case of the CICFlowMeter column name, same
            # convention as every field above - NOT semantically renamed,
            # so despite "pkts" in the name, totlen_fwd_pkts/totlen_bwd_pkts
            # are BYTE totals (CICFlowMeter's own naming quirk - "TotLen" =
            # total length in bytes - carried straight through). See
            # predict_fused.py's TARGET_METADATA for the same caveat on the
            # consumer side.
            #
            # influx_reader.py (not part of this pipeline's uploaded files)
            # needs a matching update to surface these 5 fields back as
            # "TotLen Fwd Pkts" / "TotLen Bwd Pkts" / "Pkt Len Mean" /
            # "Pkt Len Std" / "Pkt Len Var" columns - the same rename
            # gnn_config.get_dataframe()/preprocessing.py assume already
            # happens for flow_bytes_per_sec -> "Flow Bytes/s" etc. Without
            # that, DATA_SOURCE="influx" training/inference will fall
            # through to gnn_config.get_dataframe()'s missing-column
            # handling for whichever of these aren't present.
            .field("totlen_fwd_pkts", float(row["TotLen Fwd Pkts"]))
            .field("totlen_bwd_pkts", float(row["TotLen Bwd Pkts"]))
            .field("pkt_len_mean", float(row["Pkt Len Mean"]))
            .field("pkt_len_std", float(row["Pkt Len Std"]))
            .field("pkt_len_var", float(row["Pkt Len Var"]))

            .field("src_port", int(row["Src Port"]))
            .field("dst_port", int(row["Dst Port"]))
)
        self.write_api.write(bucket=self.bucket, org=self.org, record=point)


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv(
    BASE_DIR / "iot_flows.csv",
    sep=','
)

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

# =========================================================
# 1b. SOURCE IP -> SLICE MAP
# =========================================================
# Built by `python slice_labeling.py` (with gnn_config.DATA_SOURCE == "csv")
# from this SAME iot_flows.csv - one slice per real Source IP, via
# label_slices()'s per-flow clustering fallback (mode across that IP's
# flows). Since every synthetic flow below is generated from a per-Src-IP
# latent centroid fit on this same CSV (see IP_CENTROIDS_T further down),
# a generated flow for a given src_ip is the synthetic twin of that real
# IP's traffic - so tagging it with that real IP's slice is a real label,
# not a guess re-derived from synthetic (and therefore less reliable)
# feature values.
import json

IP_SLICE_MAP_PATH = BASE_DIR / "ip_slice_map.json"
UNKNOWN_SLICE = "Unknown"

if IP_SLICE_MAP_PATH.exists():
    with open(IP_SLICE_MAP_PATH) as f:
        IP_SLICE_MAP: dict[str, str] = json.load(f)
    print(f"[EngineFlow] Loaded {len(IP_SLICE_MAP)} Source IP -> Slice "
          f"entries from {IP_SLICE_MAP_PATH}")
else:
    IP_SLICE_MAP = {}
    print(
        f"[EngineFlow] WARNING: {IP_SLICE_MAP_PATH} not found - every "
        f"generated flow will be tagged '{UNKNOWN_SLICE}'. Run "
        f"`python slice_labeling.py` (with gnn_config.DATA_SOURCE == "
        f"'csv') once to generate it, then restart this script."
    )


def slice_for_ip(ip: str) -> str:
    return IP_SLICE_MAP.get(ip, UNKNOWN_SLICE)

# =========================================================
# 2. KEEP IPs (metadata only)
# =========================================================

src_ip_pool = df["Src IP"].values.copy()
dst_ip_pool = df["Dst IP"].values.copy()

# =========================================================
# 3. FEATURES (CIC FORMAT ONLY)
# =========================================================

feature_cols = [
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
    # New GNN prediction targets (see preprocessing.TARGET_COLUMNS). Added
    # here so the VAE actually models their joint distribution (with each
    # other AND with everything above, e.g. TotLen Fwd Pkts <-> Flow
    # Byts/s) instead of leaving them out of the generator entirely, which
    # would make DATA_SOURCE="influx" training silently fall back to
    # gnn_config.get_dataframe()'s missing-column handling for these 5.
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Pkt Len Mean",
    "Pkt Len Std",
    "Pkt Len Var",
    "Src Port",
    "Dst Port",
    "Protocol"
]

df["Protocol"] = df["Protocol"].astype(float)

# =========================================================
# 4. LOG TRANSFORM
# =========================================================

log_cols = [
    "Flow Duration", "Flow Byts/s", "Flow Pkts/s",
    # Same heavy-tail rationale as the 3 above (see this section's
    # docstring below - without log1p, decoder output collapses toward 0
    # and post-hoc expm1 blows up multiple orders of magnitude past what
    # training ever saw). All 5 are strongly right-skewed in this dataset
    # (e.g. Pkt Len Var's mean is ~140x its typical low value), same
    # shape that justified log1p'ing them in preprocessing.LOG1P_COLUMNS
    # on the model-training side of this pipeline - kept consistent here.
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
]
# NOTE: Flow/Fwd/Bwd IAT Mean/Std and Active/Idle Mean/Std show comparably
# heavy tails in the same distribution analysis but are deliberately left
# OUT of log_cols here, unchanged from before this refactor - that's an
# existing characteristic of this generator, not something decided as
# part of adding the 5 columns above, and changing it would change this
# generator's output for columns nobody asked to touch. Worth a deliberate
# look separately if those columns' generated values turn out to have the
# same collapse-then-blowup problem the log_cols above were added to fix.

for col in log_cols:
    df[col] = np.log1p(df[col].clip(lower=0))

# Real observed range of each log-space column, captured BEFORE
# generation starts. Used at generation time to clip decoder output
# before expm1 - see section 10. Without this, a decoder output that
# drifts even slightly outside the range it was trained on gets blown
# up exponentially by expm1, producing the multi-order-of-magnitude
# Flow Duration/Bytes/s/Packets/s values seen in the real-vs-synthetic
# comparison (500x-700,000x mean inflation).
LOG_COL_BOUNDS = {col: (float(df[col].min()), float(df[col].max())) for col in log_cols}

# =========================================================
# 5. NORMALIZATION
# =========================================================

scaler = StandardScaler()
X = scaler.fit_transform(df[feature_cols].values)
X = torch.tensor(X, dtype=torch.float32)

# =========================================================
# 6. VAE MODEL
# =========================================================

input_dim = X.shape[1]
latent_dim = 32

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
        return self.decode(z), mu, logvar

# =========================================================
# 7. TRAINING
# =========================================================

model = FlowVAE()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def loss_fn(recon, x, mu, logvar):
    recon_loss = nn.functional.mse_loss(recon, x)

    kld = -0.5 * torch.mean(
        1 + logvar - mu.pow(2) - logvar.exp()
    )

    return recon_loss + 0.05 * kld

epochs = 200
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
# 7b. TOPOLOGY (bootstrap) + BEHAVIOR PROFILES + TEMPORAL DRIFT
# =========================================================
# Fixes the three remaining generator problems - and supersedes an
# earlier session-pool-based attempt at #2/#4 (see conversation history):
# that approach tried to APPROXIMATE realistic topology with an
# artificial "heat"-weighted reuse mechanism, which turned out to need
# blind tuning against an unknown target shape and never got close
# (mean repeats/edge landed either ~10 or ~110 depending on how the
# weighting was calibrated, vs a real target of ~144, while out-degree
# swung between ~13 and ~86 vs a real target of ~3.14). Replaced with a
# fundamentally simpler, tuning-free mechanism for the topology part:
#
#   #4 Graph topology: directly bootstrap-resample (Src IP, Dst IP)
#      pairs from their REAL empirical joint distribution (computed once
#      from df below), instead of trying to reconstruct that
#      distribution's shape with an artificial process. Since we're
#      literally redrawing from the same distribution the real data
#      came from, the resulting edge-repeat/out-degree statistics match
#      by construction (up to ordinary sampling variance from generating
#      a different number of flows than the real dataset had) - no
#      tuning knobs involved.
#
#   #2 IP <-> feature decoupling: each real Src IP still gets a
#      historical "behavior profile" (a cluster in the VAE's OWN latent
#      space, from encoding the real training rows), and z is generated
#      near that profile's centroid whenever that IP is chosen - so a
#      historically high-throughput IP keeps generating high-throughput-
#      shaped flows. This part of the original design worked well
#      (measured ICC(Source IP -> Flow Bytes/s) 0.000 -> 0.028 against a
#      real target of 0.040) and is unchanged here.
#
#   #3 Temporal structure: now fully decoupled from topology (the
#      session-pool version conflated "does the same edge repeat" with
#      "how correlated are consecutive decoded values", which made the
#      two problems impossible to tune independently). A single global
#      AR(1) drift vector evolves smoothly step to step, regardless of
#      which (src, dst) pair bootstrap-resampling picks for that step,
#      and gets added to whichever profile centroid is active. This is
#      the only piece with a tuning knob (AR_RHO) left, and it now only
#      affects lag-1 autocorrelation, not topology - tune it against the
#      real ~0.133 target using the original diagnostic script, without
#      needing to re-check topology stats each time.

model.eval()
with torch.no_grad():
    MU_ALL, _ = model.encode(X)   # (N_real_rows, latent_dim) - real data's own encoding
MU_ALL = MU_ALL.numpy()

# ---------------------------------------------------------------------
# IP identity centroids (per-IP, not shared clusters)
# ---------------------------------------------------------------------
# Previously this used N_PROFILES=8 KMeans clusters, so many DIFFERENT
# Src IPs shared the exact same centroid - that caps how much of the
# generated feature variance can ever be attributed to IP identity,
# which is exactly what ICC(Source IP -> Flow Bytes/s) measures. Giving
# every distinct Src IP its own centroid (the mean of that IP's own
# encoded rows) removes that cap: between-IP separation is now limited
# only by how differently real IPs actually behaved, not by an
# arbitrary cluster count.
#
# Shrinkage toward the global mean is applied so IPs with very few real
# rows don't get a centroid that's just noise (an IP with 1-2 samples
# would otherwise get an overfit, unstable "identity"). IP_SHRINKAGE_K
# is the effective number of "prior" samples pulling toward the global
# mean - an IP with N_i real rows gets weight N_i / (N_i + K) on its own
# empirical mean. Lower K = less shrinkage = more per-IP separation
# (higher ICC) but noisier for sparse IPs; raise it if generation looks
# unstable for low-frequency IPs.
#
# Tuned 2026-07-31: measured ICC(Source IP -> Flow Bytes/s) = 0.312 vs a
# real target of 0.040, with K=5 and a reported real median per-IP group
# size of ~8-9 rows. ICC ~= sigma_between^2 / (sigma_between^2 +
# sigma_within^2), and sigma_between scales with the shrinkage weight
# w = n / (n + K). Solving the ANOVA-style ratio needed to bring
# 0.312 -> 0.040 (a ~10.9x reduction in the between/within variance
# ratio) back out to a target weight w' ~= w / sqrt(10.9) ~= 0.63/3.3 ~=
# 0.19, then K' = n*(1-w')/w' with n~8.5 gives K' ~= 36. This is a
# first-order estimate (real per-IP group sizes are heavily skewed -
# "min/median/max=3/9.0/51240" - so the true ICC integrates over that
# whole distribution, not just the median), so treat 35 as a starting
# point and re-run the ICC diagnostic script after regenerating data:
#   - ICC still above 0.040  -> raise IP_SHRINKAGE_K further (try
#     roughly doubling it: 70, 140, ...) and re-measure.
#   - ICC drops below 0.040  -> back off (e.g. bisect between the last
#     two values tried).
#   - If lag-1 autocorrelation (tuned separately via AR_RHO, target
#     ~0.133) drifts noticeably once K changes, DRIFT_SCALE is the
#     other lever - see its comment below - but change ONE of
#     {IP_SHRINKAGE_K, DRIFT_SCALE} at a time so you know which knob
#     moved which metric.
IP_SHRINKAGE_K = 35

IP_SHRINKAGE_N_CAP = 40  # caps effective n so high-volume IPs also get
# meaningfully shrunk - w=n/(n+K) alone put those IPs' weight at ~0.999
# regardless of K, since K would need to be in the tens of thousands to
# touch them, at which point every small IP gets crushed instead.

_global_mu_mean = MU_ALL.mean(axis=0)

_mu_df = pd.DataFrame(MU_ALL)
_mu_df["ip"] = df["Src IP"].values

IP_CENTROIDS = {}
for ip, group in _mu_df.groupby("ip"):
    ip_rows = group.drop(columns="ip").values
    n_i = len(ip_rows)
    n_eff = min(n_i, IP_SHRINKAGE_N_CAP)
    w = n_eff / (n_eff + IP_SHRINKAGE_K)
    IP_CENTROIDS[ip] = w * ip_rows.mean(axis=0) + (1 - w) * _global_mu_mean

IP_CENTROIDS_T = {ip: torch.tensor(v, dtype=torch.float32) for ip, v in IP_CENTROIDS.items()}
_GLOBAL_MEAN_T = torch.tensor(_global_mu_mean, dtype=torch.float32)

print(f"Behavior profiles: {len(IP_CENTROIDS_T)} per-IP centroids "
      f"(shrinkage K={IP_SHRINKAGE_K})")


def centroid_for_ip(ip):
    """Real IPs (drawn from src_ip_pool, so always in IP_CENTROIDS_T) get
    their own centroid. Fallback exists only for safety."""
    return IP_CENTROIDS_T.get(ip, _GLOBAL_MEAN_T)


# Real empirical (Src IP, Dst IP) pair frequencies - resampling from this
# (with replacement) reproduces real out-degree/edge-repeat statistics
# without needing to approximate their shape. Built once, here, since it
# only depends on the real training data (df), not on anything generated.
_pair_counts = df.groupby(["Src IP", "Dst IP"]).size()
REAL_PAIRS = list(_pair_counts.index)                              # [(src, dst), ...]
REAL_PAIR_WEIGHTS = (_pair_counts.values / _pair_counts.values.sum())
print(f"Topology: bootstrap-resampling from {len(REAL_PAIRS)} real (Src IP, Dst IP) "
      f"pairs (mean real repeats/edge: {_pair_counts.mean():.2f})")


def sample_real_pair():
    idx = np.random.choice(len(REAL_PAIRS), p=REAL_PAIR_WEIGHTS)
    return REAL_PAIRS[idx]


AR_RHO = 0.5   # tune against the real ~0.133 lag-1 autocorrelation target -
               # see the section docstring above for why this is now the
               # ONLY topology-unrelated knob left to adjust for problem #3.

# Scales the AR(1) drift added on top of each IP's centroid. With
# per-IP centroids now much closer together than the old 8 shared
# cluster centroids were (many real IPs are behaviorally similar), a
# full-variance (rho=1-normalized) noise term is more likely to swamp
# the per-IP signal and drag ICC back down. DRIFT_SCALE < 1 shrinks the
# noise floor relative to the identity signal, directly trading temporal
# spread for ICC - raise it back toward 1.0 if lag-1 autocorrelation
# drops too far below the ~0.133 target while tuning for ICC.
#
# Left unchanged (0.4) while IP_SHRINKAGE_K above was raised 5 -> 35:
# this is the SECONDARY ICC lever. Only touch this one next, and only if
# after re-measuring ICC with the new IP_SHRINKAGE_K it's still off
# target AND raising K further would push lag-1 autocorrelation too far
# from the ~0.133 target - in that case split the correction between the
# two knobs instead of pushing K alone.
DRIFT_SCALE = 1.2  # raised from 0.4: measured ms_within (synthetic) was
# ~240x smaller than real's, independent of centroid shrinkage.

_global_z_drift = torch.zeros(latent_dim)


def next_flow_z():
    """One step: pick a topologically-realistic (src, dst) pair, and a z
    that's both IP-behavior-coupled (via that src's OWN centroid) and
    temporally smooth (via the global AR(1) drift, independent of which
    pair got picked). Returns (src, dst, z)."""
    global _global_z_drift
    src, dst = sample_real_pair()
    centroid = centroid_for_ip(src)
    eps = torch.randn(latent_dim)
    _global_z_drift = AR_RHO * _global_z_drift + (1 - AR_RHO ** 2) ** 0.5 * eps
    z = (centroid + DRIFT_SCALE * _global_z_drift).unsqueeze(0)
    return src, dst, z


# =========================================================
# 7c. DIRECT PER-TARGET IDENTITY BLEND
# =========================================================
# WHY THIS EXISTS: IP_CENTROIDS above operates on the VAE's single
# entangled 32-dim latent space, shared across every feature. One
# shrinkage weight (IP_SHRINKAGE_K) on that shared space can only hit
# ONE target ICC well - it was tuned against "Flow Bytes/s" (real ICC
# ~0.04) back when that was the model's only prediction target. Since
# then, the GNN's actual prediction targets (preprocessing.TARGET_COLUMNS)
# has grown to 7 columns whose REAL per-node ICC varies enormously - from
# ~0 (TotLen Fwd/Bwd Pkts: 0.012 / -0.002) up to ~0.27 (Flow IAT Mean) -
# and a single shared K structurally cannot reproduce 7 different target
# ICCs at once (see compare_real_vs_synthetic.ipynb's ICC section for the
# measured per-column real-vs-synthetic gap that motivated this).
#
# Rather than hunting for a better compromise K (impossible by
# construction - it's one lever for seven different targets), this adds a
# SEPARATE, DIRECT correction in scaled-feature space (X-space, i.e. after
# log1p+StandardScaler - the same space model.decode() outputs into),
# applied ONLY to the 7 target columns, layered on top of everything
# above: topology (section 7b), temporal drift (AR_RHO/DRIFT_SCALE), and
# every OTHER feature's existing centroid-based identity signal are all
# left exactly as they were.
#
# MECHANISM: blend each target column of the decoded output toward that
# Src IP's OWN real per-column mean (in the same X-space), at a fixed
# weight w:
#
#     decoded_final[j] = w * ip_feature_mean[src_ip][j] + (1-w) * decoded_raw[j]
#
# DERIVATION of w=0.5: model decoded_raw's between-IP variance as ~0 for
# these columns (that's the diagnosed bug - measured synthetic ICC was
# 0.003-0.03 across all 7) and its within-IP variance as ~matching real
# (order-of-magnitude comparable per compare_real_vs_synthetic.ipynb's
# per-feature std comparison). ip_feature_mean is a real per-IP mean with
# near-zero internal shrinkage (see IDENTITY_SHRINKAGE_K below), so it
# carries close to the REAL between-IP variance for that column, and
# being deterministic per IP, contributes zero within-IP variance on its
# own. Under those two assumptions:
#
#     ICC(blend) = w^2 * sigma_b,real^2
#                  / (w^2 * sigma_b,real^2 + (1-w)^2 * sigma_w,real^2)
#
# Substituting ICC_real = sigma_b,real^2 / (sigma_b,real^2 + sigma_w,real^2)
# and solving ICC(blend) = ICC_real for w gives w = 1-w, i.e. w = 0.5 -
# REGARDLESS of what ICC_real actually is for a given column. That's why
# ONE blend weight works for all 7 targets simultaneously despite their
# real ICCs ranging from ~0 to ~0.27: a column with near-zero real ICC has
# near-zero sigma_b,real^2, so the blend naturally reproduces ~0 no matter
# what w is; a column with high real ICC gets proportionally more identity
# signal pulled in. This is a first-order approximation (the two
# assumptions above won't hold exactly in practice) - re-run
# compare_real_vs_synthetic.ipynb's ICC section after regenerating data
# and adjust TARGET_IDENTITY_BLEND_WEIGHT per the result:
#   - a column's synthetic ICC still noticeably below its real ICC -> raise
#     the weight (toward 1.0).
#   - a column's synthetic ICC overshot past its real ICC -> lower the
#     weight (toward 0.0).
# A single global weight is a compromise across 7 columns just like
# IP_SHRINKAGE_K was across 1 - the w=0.5 math above is why that
# compromise should be far less lossy here than it was for a shared LATENT
# shrinkage, but it's still not exact per-column control. If tuning ever
# needs to go further (e.g. one column consistently won't cooperate),
# TARGET_IDENTITY_BLEND_WEIGHT can be split into a per-column dict the
# same way IP_SHRINKAGE_K would have needed to be for the old mechanism -
# just not the first thing to reach for.
TARGET_IDENTITY_BLEND_WEIGHT = 0.5

# Columns this blend applies to - MUST mirror preprocessing.TARGET_COLUMNS.
# Kept as a literal list here (not imported) the same way feature_cols/
# log_cols/output_cols above already mirror preprocessing.py's constants,
# rather than adding a new cross-package import between Engine/ and GNN/.
TARGET_BLEND_COLS = [
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Flow IAT Mean", "Flow IAT Std",
    "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
]
_target_blend_idx = [feature_cols.index(c) for c in TARGET_BLEND_COLS]

# Deliberately LIGHT internal shrinkage here (vs. IP_SHRINKAGE_K=35 above)
# - just enough to stabilize IPs with very few real rows (the sparse tail
# down to min=3 rows/IP per compare_real_vs_synthetic.ipynb's printed ICC
# group sizes), NOT to control ICC itself - that's
# TARGET_IDENTITY_BLEND_WEIGHT's job (see derivation above, which assumed
# ip_feature_mean carries ~real between-IP variance; heavy shrinkage here
# would violate that assumption and require compensating with a higher
# blend weight instead).
IDENTITY_SHRINKAGE_K = 3
IDENTITY_SHRINKAGE_N_CAP = 40  # same rationale as IP_SHRINKAGE_N_CAP above

_X_np = X.numpy()
_global_feature_mean = _X_np.mean(axis=0)[_target_blend_idx]

_feat_df = pd.DataFrame(_X_np[:, _target_blend_idx], columns=TARGET_BLEND_COLS)
_feat_df["ip"] = df["Src IP"].values

FEATURE_IP_MEANS = {}
for ip, group in _feat_df.groupby("ip"):
    ip_rows = group.drop(columns="ip").values
    n_i = len(ip_rows)
    n_eff = min(n_i, IDENTITY_SHRINKAGE_N_CAP)
    w_id = n_eff / (n_eff + IDENTITY_SHRINKAGE_K)
    FEATURE_IP_MEANS[ip] = w_id * ip_rows.mean(axis=0) + (1 - w_id) * _global_feature_mean

print(f"Identity blend: {len(FEATURE_IP_MEANS)} per-IP target-column means "
      f"(shrinkage K={IDENTITY_SHRINKAGE_K}, blend weight={TARGET_IDENTITY_BLEND_WEIGHT}) "
      f"for columns {TARGET_BLEND_COLS}")


def blend_target_identity(flow_row: np.ndarray, src_ip: str) -> np.ndarray:
    """
    flow_row: model.decode(z)'s raw (1, input_dim) output, in X-space
    (BEFORE scaler.inverse_transform). Mutates and returns flow_row with
    TARGET_BLEND_COLS pulled toward src_ip's own real per-column mean -
    see the section 7c docstring above for why w=0.5 reproduces each
    column's real ICC without needing a per-column weight.
    """
    ip_means = FEATURE_IP_MEANS.get(src_ip)
    if ip_means is None:
        return flow_row  # unseen IP (shouldn't happen - src comes from REAL_PAIRS)
    w = TARGET_IDENTITY_BLEND_WEIGHT
    flow_row[0, _target_blend_idx] = w * ip_means + (1 - w) * flow_row[0, _target_blend_idx]
    return flow_row



# =========================================================
# 8. STREAM GENERATOR CONTROL
# =========================================================

class State:
    def __init__(self):
        self.running = True

def control(state):   
    while state.running:       
        
        if input() == "q":
            state.running = False
            print("Stopping generator...")

state = State()

threading.Thread(
    target=control,
    args=(state,),
    daemon=True
).start()

# =========================================================
# 9. OUTPUT CONFIG
# =========================================================

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
output_file = f"generated_flows_{timestamp}.csv"
write_header = True

output_cols = [
    "Timestamp",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Flow Byts/s",
    "Flow Pkts/s",
    "TotLen Fwd Pkts",  # new GNN prediction target - see feature_cols above
    "TotLen Bwd Pkts",  # new GNN prediction target - see feature_cols above
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Pkt Len Mean",     # new GNN prediction target - see feature_cols above
    "Pkt Len Std",      # new GNN prediction target - see feature_cols above
    "Pkt Len Var",      # new GNN prediction target - see feature_cols above
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
    "Slice"   # see section 1b - not a real CICFlowMeter column; dropped
              # from the LOCAL CSV write below (via .drop()) so that file
              # keeps the original schema, but kept here so it survives
              # into the dict passed to influx.save_flows(), which needs
              # it to set the "slice" tag.
]

# =========================================================
# 10. GENERATION LOOP
# =========================================================

model.eval()

print("\n[RUNNING FLOW GENERATOR]")
print("Press 'q' + Enter to stop\n")

influx = InfluxWriter()
while state.running:
    generation_start = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")

    # z, Src IP, and Dst IP now all come from the same step - see section
    # 7b above for how this fixes IP<->feature decoupling (#2), graph
    # topology (#4), and i.i.d. sampling (#3).
    src_ip, dst_ip, z = next_flow_z()

    with torch.no_grad():
        flow = model.decode(z).numpy()

    # Direct per-target ICC correction - see section 7c above. Must run
    # BEFORE inverse_transform (blend is derived/calibrated in X-space,
    # i.e. post-log1p+StandardScaler - the same space decode() outputs
    # into - not in real units).
    flow = blend_target_identity(flow, src_ip)

    flow = scaler.inverse_transform(flow)
    flow = np.nan_to_num(flow)

    df_row = pd.DataFrame(flow, columns=feature_cols)
    df_row["Timestamp"] = generation_start

    # ---------------- IPs ----------------
    df_row["Src IP"] = src_ip
    df_row["Dst IP"] = dst_ip

    # ---------------- SLICE LABEL ----------------
    # See section 1b - this is the same slice the real src_ip's flows in
    # iot_flows.csv were assigned (SLICE_COLUMN itself, not a device
    # label to re-derive from), not something re-derived from this
    # synthetic row's own (noisier) feature values.
    df_row["Slice"] = slice_for_ip(src_ip)

    # ---------------- POSTPROCESS ----------------
    df_row["Protocol"] = df_row["Protocol"].round().clip(0, 255)

    df_row["Src Port"] = df_row["Src Port"].clip(0, 65535).astype(int)
    df_row["Dst Port"] = df_row["Dst Port"].clip(0, 65535).astype(int)

    for col in log_cols:
        lo, hi = LOG_COL_BOUNDS[col]
        # Clip in log-space, BEFORE expm1. expm1 is convex, so a decoder
        # value that drifts past what training ever produced gets
        # amplified exponentially in real-space if clipped only with
        # lower=0 afterward (e.g. expm1(60) ~= 1e26). Clipping here to
        # the real data's own observed range keeps generated flows
        # numerically inside the space the downstream scaler/model
        # pipeline was actually built for.
        df_row[col] = np.expm1(df_row[col].clip(lower=lo, upper=hi))

    numeric_cols = df_row.select_dtypes(include=[np.number]).columns
    df_row[numeric_cols] = df_row[numeric_cols].clip(lower=0)

    # ---------------- FORMAT FIX ----------------
    df_row = df_row[output_cols]

    # ---------------- SAVE ----------------
    # Local CSV keeps the original CICFlowMeter-style schema - Slice isn't
    # part of that, it's metadata for the Influx path only (see section 1b).
    df_row.drop(columns=["Slice"]).to_csv(
        output_file,
        mode="a",
        header=write_header,
        index=False,
        sep=";"
    )

    write_header = False

    print(df_row.iloc[0].to_dict())
    influx.save_flows(df_row.iloc[0].to_dict())
    

try:
    influx.write_api.close()
    influx.client.close()
except Exception as e:
    print(e)

del influx