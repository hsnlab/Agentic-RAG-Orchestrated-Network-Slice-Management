"""
flow_generator.py
==================
The VAE flow generator as a reusable object, for code that wants synthetic
flows in-process (the orchestrator, tests) instead of streaming them into
InfluxDB the way generate_flows.py does:

    gen = FlowGenerator()        # loads vae_artifacts/vae_checkpoint.pt
    flows = gen.generate(300)    # DataFrame with the columns generate_flows.py writes

Each flow is made exactly as generate_flows.py always made it: a
topologically realistic (src, dst) pair from the real data, a latent drawn
around the src IP's own centroid plus a shared AR(1) drift, decoded by the
VAE, target columns blended toward that IP's real means, inverse-scaled and
post-processed - see train_vae.py for the design. Everything comes from the
one checkpoint train_vae.py writes; nothing here touches iot_flows.csv or
InfluxDB.
"""

import json
from datetime import datetime, UTC
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from flow_vae_model import FlowVAE

BASE_DIR = Path(__file__).resolve().parent          # .../Engine
DEFAULT_CHECKPOINT_PATH = BASE_DIR / "vae_artifacts" / "vae_checkpoint.pt"

# Built by `python slice_labeling.py` (with gnn_config.DATA_SOURCE == "csv")
# from the SAME iot_flows.csv train_vae.py trained on - one slice per real
# Source IP, via label_slices()'s per-flow clustering fallback (mode
# across that IP's flows). Since every synthetic flow is generated from a
# per-Src-IP latent centroid fit on that same CSV (loaded from the
# checkpoint), a generated flow for a given src_ip is the synthetic twin of
# that real IP's traffic - so tagging it with that real IP's slice is a
# real label, not a guess re-derived from synthetic (and therefore less
# reliable) feature values.
IP_SLICE_MAP_PATH = BASE_DIR / "ip_slice_map.json"
UNKNOWN_SLICE = "Unknown"

OUTPUT_COLS = [
    "Timestamp",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Flow Byts/s",
    "Flow Pkts/s",
    "TotLen Fwd Pkts",  # GNN prediction target - see train_vae.py's feature_cols
    "TotLen Bwd Pkts",  # GNN prediction target - see train_vae.py's feature_cols
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Pkt Len Mean",     # GNN prediction target - see train_vae.py's feature_cols
    "Pkt Len Std",      # GNN prediction target - see train_vae.py's feature_cols
    "Pkt Len Var",      # GNN prediction target - see train_vae.py's feature_cols
    "Active Mean",
    "Active Std",
    "Idle Mean",
    "Idle Std",
    "Slice",  # not a CICFlowMeter column - the src IP's slice (see
              # IP_SLICE_MAP_PATH); generate_flows.py drops it from its CSV
              # and writes it to InfluxDB as the "slice" tag.
]


class FlowGenerator:
    """Synthetic flow source backed by a train_vae.py checkpoint. Holds the
    AR(1) drift state, so consecutive generate() calls continue one smooth
    stream rather than restarting it."""

    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT_PATH, ip_slice_map_path=IP_SLICE_MAP_PATH):
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No VAE checkpoint at {checkpoint_path}. Run `python train_vae.py` "
                f"first (it writes to {DEFAULT_CHECKPOINT_PATH} by default)."
            )
        ckpt = torch.load(checkpoint_path, weights_only=False)
        self.checkpoint_path = checkpoint_path
        print(f"[flow_generator] Loaded checkpoint '{checkpoint_path}' "
              f"(trained_at={ckpt.get('trained_at', '?')}, "
              f"source_csv={ckpt.get('source_csv', '?')}, "
              f"n_real_rows={ckpt.get('n_real_rows', '?')})")

        self.model = FlowVAE(ckpt["input_dim"], ckpt["latent_dim"])
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.scaler = ckpt["scaler"]
        self.feature_cols = ckpt["feature_cols"]
        self.log_cols = ckpt["log_cols"]
        self.log_col_bounds = ckpt["log_col_bounds"]

        self.ip_centroids = ckpt["ip_centroids"]
        self.global_mean = ckpt["global_mean"]
        self.latent_dim = ckpt["latent_dim"]

        self.real_pairs = ckpt["real_pairs"]
        self.real_pair_weights = ckpt["real_pair_weights"]

        self.ar_rho = ckpt["ar_rho"]
        self.drift_scale = ckpt["drift_scale"]

        self.target_blend_cols = ckpt["target_blend_cols"]
        self.feature_ip_means = ckpt["feature_ip_means"]
        self.target_identity_blend_weight = ckpt["target_identity_blend_weight"]
        # Derived fresh from feature_cols + target_blend_cols rather than
        # persisted directly - trivial to recompute, and recomputing means it
        # can never silently go stale relative to feature_cols if the
        # checkpoint format changes.
        self._target_blend_idx = [self.feature_cols.index(c) for c in self.target_blend_cols]

        # Live per-generator state - there's no meaningful drift state to
        # persist between separate generation runs.
        self._global_z_drift = torch.zeros(self.latent_dim)

        ip_slice_map_path = Path(ip_slice_map_path)
        if ip_slice_map_path.exists():
            with open(ip_slice_map_path) as f:
                self.ip_slice_map: dict[str, str] = json.load(f)
            print(f"[flow_generator] Loaded {len(self.ip_slice_map)} Source IP -> Slice "
                  f"entries from {ip_slice_map_path}")
        else:
            self.ip_slice_map = {}
            print(f"[flow_generator] WARNING: {ip_slice_map_path} not found - every "
                  f"generated flow will be tagged '{UNKNOWN_SLICE}'. Run "
                  f"`python slice_labeling.py` (with gnn_config.DATA_SOURCE == "
                  f"'csv') once to generate it.")

    def slice_for_ip(self, ip: str) -> str:
        return self.ip_slice_map.get(ip, UNKNOWN_SLICE)

    # =========================================================
    # TOPOLOGY + BEHAVIOR PROFILE + TEMPORAL DRIFT SAMPLING
    # =========================================================
    # See train_vae.py's section 6 docstring for the full design rationale
    # (topology bootstrap-resampling, per-IP latent centroids, AR(1) drift).

    def _sample_real_pair(self):
        idx = np.random.choice(len(self.real_pairs), p=self.real_pair_weights)
        return self.real_pairs[idx]

    def _centroid_for_ip(self, ip):
        """Real IPs (drawn from real_pairs, so always in ip_centroids) get
        their own centroid. Fallback exists only for safety."""
        return self.ip_centroids.get(ip, self.global_mean)

    def _next_flow_z(self):
        """One step: pick a topologically-realistic (src, dst) pair, and a z
        that's both IP-behavior-coupled (via that src's OWN centroid) and
        temporally smooth (via the global AR(1) drift, independent of which
        pair got picked). Returns (src, dst, z)."""
        src, dst = self._sample_real_pair()
        centroid = self._centroid_for_ip(src)
        eps = torch.randn(self.latent_dim)
        self._global_z_drift = self.ar_rho * self._global_z_drift + (1 - self.ar_rho ** 2) ** 0.5 * eps
        z = (centroid + self.drift_scale * self._global_z_drift).unsqueeze(0)
        return src, dst, z

    # =========================================================
    # DIRECT PER-TARGET IDENTITY BLEND
    # =========================================================
    # See train_vae.py's section 7 docstring for why one blend weight
    # (target_identity_blend_weight) reproduces each of the 7 target
    # columns' real ICC. feature_ip_means (the per-IP real means this blends
    # toward) is precomputed in the checkpoint - only the blend happens here.

    def _blend_target_identity(self, flow_row: np.ndarray, src_ip: str) -> np.ndarray:
        """
        flow_row: model.decode(z)'s raw (1, input_dim) output, in X-space
        (BEFORE scaler.inverse_transform). Mutates and returns flow_row with
        target_blend_cols pulled toward src_ip's own real per-column mean.
        """
        ip_means = self.feature_ip_means.get(src_ip)
        if ip_means is None:
            return flow_row  # unseen IP (shouldn't happen - src comes from real_pairs)
        w = self.target_identity_blend_weight
        flow_row[0, self._target_blend_idx] = w * ip_means + (1 - w) * flow_row[0, self._target_blend_idx]
        return flow_row

    def generate(self, n: int = 1, timestamps=None) -> pd.DataFrame:
        """
        n synthetic flows as a DataFrame with OUTPUT_COLS. timestamps: one
        Timestamp per flow (or a single value for all); defaults to the
        current UTC time to the second, as generate_flows.py writes it.
        """
        srcs, dsts, zs = [], [], []
        for _ in range(n):
            src, dst, z = self._next_flow_z()
            srcs.append(src)
            dsts.append(dst)
            zs.append(z)

        # Decoded as one batch: the decoder's BatchNorm layers run in eval
        # mode (running statistics), so each row decodes exactly as it would
        # on its own.
        with torch.no_grad():
            flows = self.model.decode(torch.cat(zs)).numpy()

        # Direct per-target ICC correction. Must run BEFORE inverse_transform
        # (the blend is derived/calibrated in X-space, i.e.
        # post-log1p+StandardScaler - the space decode() outputs into - not
        # in real units).
        for i, src in enumerate(srcs):
            self._blend_target_identity(flows[i:i + 1], src)

        flows = np.nan_to_num(self.scaler.inverse_transform(flows))

        df = pd.DataFrame(flows, columns=self.feature_cols)
        if timestamps is None:
            timestamps = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        df["Timestamp"] = timestamps

        # ---------------- IPs + SLICE LABEL ----------------
        # The slice is the one the real src_ip's flows in iot_flows.csv were
        # assigned, not something re-derived from this synthetic row's own
        # (noisier) feature values - see IP_SLICE_MAP_PATH above.
        df["Src IP"] = srcs
        df["Dst IP"] = dsts
        df["Slice"] = [self.slice_for_ip(s) for s in srcs]

        # ---------------- POSTPROCESS ----------------
        df["Protocol"] = df["Protocol"].round().clip(0, 255)

        df["Src Port"] = df["Src Port"].clip(0, 65535).astype(int)
        df["Dst Port"] = df["Dst Port"].clip(0, 65535).astype(int)

        for col in self.log_cols:
            lo, hi = self.log_col_bounds[col]
            # Clip in log-space, BEFORE expm1. expm1 is convex, so a decoder
            # value that drifts past what training ever produced gets
            # amplified exponentially in real-space if clipped only with
            # lower=0 afterward (e.g. expm1(60) ~= 1e26). Clipping here to
            # the real data's own observed range keeps generated flows
            # numerically inside the space the downstream scaler/model
            # pipeline was actually built for.
            df[col] = np.expm1(df[col].clip(lower=lo, upper=hi))

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].clip(lower=0)

        return df[OUTPUT_COLS]
