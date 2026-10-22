"""
train_vae.py
=============
Trains the synthetic-flow generator's VAE on real CICFlowMeter-format
flow data, builds its per-IP behavior profiles / topology bootstrap pool
/ target-identity blend means, and persists ALL of it into ONE checkpoint
file - everything generate_flows.py needs to stream synthetic flows,
without generate_flows.py ever touching iot_flows.csv, fitting a scaler,
or running any training itself.

This file and generate_flows.py used to be one script (EngineFlow.py).
Splitting them means: retraining (this file, slow - a couple minutes)
and streaming (generate_flows.py, meant to run indefinitely) are now
separate processes with separate lifecycles - you can kill/restart the
generator without retraining, rerun it multiple times against the same
checkpoint, or retrain on updated data without interrupting a live
generation run (start the new run against the new checkpoint, then stop
the old one). Neither script needs anything the other one owns:
train_vae.py never opens an InfluxDB connection or needs INFLUX_TOKEN;
generate_flows.py never reads iot_flows.csv or needs scikit-learn's
StandardScaler.fit (only .transform, via the loaded scaler).

Run this whenever the underlying real flow data changes (a new
iot_flows.csv, or the feature/target set changes) and the generator
needs retraining.

Usage:
    python train_vae.py
Output:
    <BASE_DIR>/vae_artifacts/vae_checkpoint.pt
"""

from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

from flow_vae_model import FlowVAE

# =========================================================
# 0. PATHS
# =========================================================
# This file lives in <project_root>/Engine/train_vae.py. No .env / Influx
# credentials needed here at all - unlike the old monolithic
# EngineFlow.py, this half of the split never talks to InfluxDB, so it
# has no INFLUX_TOKEN requirement and can run in any environment that can
# read iot_flows.csv (e.g. CI, a dev machine without DB access).
BASE_DIR = Path(__file__).resolve().parent          # .../Engine
OUTPUT_DIR = BASE_DIR / "vae_artifacts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_PATH = OUTPUT_DIR / "vae_checkpoint.pt"

# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv(
    BASE_DIR / "iot_flows.csv",
    sep=','
)

df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

# =========================================================
# 2. FEATURES (CIC FORMAT ONLY)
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
    # GNN prediction targets (see preprocessing.TARGET_COLUMNS). Included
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
# 3. LOG TRANSFORM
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
# generation starts. generate_flows.py clips decoder output to this range
# before expm1 - without it, a decoder output that drifts even slightly
# outside the range it was trained on gets blown up exponentially by
# expm1, producing multi-order-of-magnitude values.
LOG_COL_BOUNDS = {col: (float(df[col].min()), float(df[col].max())) for col in log_cols}

# =========================================================
# 4. NORMALIZATION
# =========================================================

scaler = StandardScaler()
X = scaler.fit_transform(df[feature_cols].values)
X = torch.tensor(X, dtype=torch.float32)

# =========================================================
# 5. VAE MODEL + TRAINING
# =========================================================

input_dim = X.shape[1]
latent_dim = 32

model = FlowVAE(input_dim, latent_dim)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

def loss_fn(recon, x, mu, logvar):
    recon_loss = torch.nn.functional.mse_loss(recon, x)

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
# 6. TOPOLOGY (bootstrap) + BEHAVIOR PROFILES + TEMPORAL DRIFT CONFIG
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
#      and gets added to whichever profile centroid is active. AR_RHO/
#      DRIFT_SCALE are the tuning knobs, applied live by
#      generate_flows.py (not baked into anything computed here) - tune
#      them against the real ~0.133 lag-1-autocorrelation target using
#      the ICC/autocorrelation diagnostic notebook.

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
#     other lever - see generate_flows.py - but change ONE of
#     {IP_SHRINKAGE_K, DRIFT_SCALE} at a time so you know which knob
#     moved which metric.
#
# RE-TUNED 2026-08 after the direct per-target identity blend (below)
# was added: once that blend gave the 7 GNN target columns their OWN
# dedicated, per-target-correct identity mechanism, this shared latent
# centroid's job shrank to "carry identity for the OTHER features" (Flow
# Bytes/s, Flow Packets/s, Duration, Active/Idle, Bwd IAT) - it no longer
# needs to (and, it turns out, actively should NOT) inject much identity
# signal into the 7 target columns at all, since the blend below already
# handles those.
#
# Diagnostic evidence that it still was: after adding the blend at
# w=0.5, "TotLen Fwd Pkts" - whose REAL ICC is ~0.012, essentially noise
# - measured synthetic ICC = 0.172. The blend mechanism cannot produce
# that on its own (validated separately: it reproduces ~0 ICC for a ~0
# real-ICC column, by construction - see its derivation comment below).
# The only other identity-injection mechanism in the pipeline is THIS
# centroid - and because it operates on the VAE's single entangled
# latent space rather than per-feature, its per-IP pull on Flow Bytes/s
# drags along every feature CORRELATED with Flow Bytes/s, including
# TotLen Fwd/Bwd Pkts (throughput and total-bytes-moved are naturally
# correlated) - contaminating a column the blend was supposed to control
# independently. The same contamination, smaller and harder to see, is
# compounding with the blend on the other 5 targets too (all 7 came back
# with synthetic ICC ABOVE real ICC after the blend was added - see
# compare_real_vs_synthetic.ipynb's ICC section from 2026-08).
#
# Fix: raise K further (continuing the doubling sequence the note above
# already recommended: 35 -> 70 -> 140) to shrink this mechanism's
# overall pull, reducing its indirect leakage into the 7 target columns.
# This will likely also pull Flow Bytes/s's OWN ICC below its 0.040
# target - accepted deliberately: Flow Bytes/s is a feature, not one of
# the model's 7 prediction targets, so under-shooting its ICC a bit
# matters far less than the contamination it was causing.
#
# Re-measure BOTH the 7-target ICC diagnostic (the blend's job - should
# move toward each target's real value, not just decrease) and
# Flow Bytes/s's own ICC (this mechanism's original job) before touching
# TARGET_IDENTITY_BLEND_WEIGHT (below) again - if target-column ICC is
# still above real after this change, THAT's the next thing to lower, now
# that this contamination source has been dealt with separately.
IP_SHRINKAGE_K = 140

IP_SHRINKAGE_N_CAP = 40  # caps effective n so high-volume IPs also get
# meaningfully shrunk - w=n/(n+K) alone put those IPs' weight at ~0.999
# regardless of K, since K would need to be in the tens of thousands to
# touch them, at which point every small IP gets crushed instead.

_global_mu_mean = MU_ALL.mean(axis=0)
_mu_df = pd.DataFrame(MU_ALL, columns=[f"z{i}" for i in range(latent_dim)])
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

# Real empirical (Src IP, Dst IP) pair frequencies - resampling from this
# (with replacement) reproduces real out-degree/edge-repeat statistics
# without needing to approximate their shape. Built once, here, since it
# only depends on the real training data (df), not on anything generated.
_pair_counts = df.groupby(["Src IP", "Dst IP"]).size()
REAL_PAIRS = list(_pair_counts.index)                              # [(src, dst), ...]
REAL_PAIR_WEIGHTS = (_pair_counts.values / _pair_counts.values.sum())
print(f"Topology: bootstrap-resampling from {len(REAL_PAIRS)} real (Src IP, Dst IP) "
      f"pairs (mean real repeats/edge: {_pair_counts.mean():.2f})")

# AR_RHO/DRIFT_SCALE are APPLIED at generation time (they drive a live,
# per-generated-flow AR(1) drift - see generate_flows.py's next_flow_z),
# not baked into anything computed here. Persisted so generate_flows.py
# doesn't need its own copy of these tuning constants to duplicate (and
# risk drifting out of sync with) whatever this checkpoint was actually
# built/tuned against.
AR_RHO = 0.5   # tune against the real ~0.133 lag-1 autocorrelation target.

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

# =========================================================
# 7. DIRECT PER-TARGET IDENTITY BLEND (means only - blend itself
#    happens live in generate_flows.py)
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
# above: topology, temporal drift, and every OTHER feature's existing
# centroid-based identity signal are all left exactly as they were.
#
# MECHANISM (applied live, per generated flow, in generate_flows.py):
# blend each target column of the decoded output toward that Src IP's OWN
# real per-column mean (in the same X-space), at a fixed weight w:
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
# log_cols above already mirror preprocessing.py's constants, rather than
# adding a new cross-package import between Engine/ and GNN/.
TARGET_BLEND_COLS = [
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Flow IAT Mean", "Flow IAT Std",
    "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
]
_target_blend_idx = [feature_cols.index(c) for c in TARGET_BLEND_COLS]

# Deliberately LIGHT internal shrinkage here (vs. IP_SHRINKAGE_K=140
# above) - just enough to stabilize IPs with very few real rows (the
# sparse tail down to min=3 rows/IP per compare_real_vs_synthetic.ipynb's
# printed ICC group sizes), NOT to control ICC itself - that's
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

# =========================================================
# 8. PERSIST CHECKPOINT
# =========================================================
# Everything generate_flows.py needs, in one file. Deliberately does NOT
# include df/X/MU_ALL themselves (the raw/intermediate training data) -
# only the derived artifacts generation actually uses - so the checkpoint
# stays small and generate_flows.py has no way to accidentally depend on
# something that should have been baked into IP_CENTROIDS/
# FEATURE_IP_MEANS already.
torch.save({
    "model_state": model.state_dict(),
    "input_dim": input_dim,
    "latent_dim": latent_dim,

    "scaler": scaler,
    "feature_cols": feature_cols,
    "log_cols": log_cols,
    "log_col_bounds": LOG_COL_BOUNDS,

    "ip_centroids": IP_CENTROIDS_T,       # dict[str, Tensor(latent_dim,)]
    "global_mean": _GLOBAL_MEAN_T,        # Tensor(latent_dim,) - centroid_for_ip fallback

    "real_pairs": REAL_PAIRS,             # [(src_ip, dst_ip), ...]
    "real_pair_weights": REAL_PAIR_WEIGHTS,

    "ar_rho": AR_RHO,
    "drift_scale": DRIFT_SCALE,

    "target_blend_cols": TARGET_BLEND_COLS,
    "feature_ip_means": FEATURE_IP_MEANS,  # dict[str, ndarray(len(TARGET_BLEND_COLS),)]
    "target_identity_blend_weight": TARGET_IDENTITY_BLEND_WEIGHT,

    # Provenance/debugging metadata only - not used by generate_flows.py's
    # actual generation logic, but useful when inspecting a checkpoint
    # later to know how it was built.
    "trained_at": datetime.now(UTC).isoformat(),
    "source_csv": str(BASE_DIR / "iot_flows.csv"),
    "n_real_rows": len(df),
    "epochs": epochs,
    "ip_shrinkage_k": IP_SHRINKAGE_K,
    "ip_shrinkage_n_cap": IP_SHRINKAGE_N_CAP,
    "identity_shrinkage_k": IDENTITY_SHRINKAGE_K,
    "identity_shrinkage_n_cap": IDENTITY_SHRINKAGE_N_CAP,
}, CHECKPOINT_PATH)

print(f"\nSaved VAE checkpoint to: {CHECKPOINT_PATH}")
<<<<<<< HEAD
print("Run generate_flows.py to start streaming synthetic flows from it.")
=======
print("Run generate_flows.py to start streaming synthetic flows from it.")
>>>>>>> e5c8ac61dea2d1aa08758d07bc754c12d839642f
