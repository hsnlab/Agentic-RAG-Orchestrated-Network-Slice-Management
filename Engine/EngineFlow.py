"""
EngineFlow.py has been split into two scripts, so VAE training and flow
generation can run and be re-run independently of each other:

  - train_vae.py       Trains the VAE + builds per-IP behavior profiles /
                        topology bootstrap pool / target-identity blend
                        means, from iot_flows.csv. Run this first, and
                        again whenever the underlying real data changes.
                        Writes a checkpoint to vae_artifacts/vae_checkpoint.pt.

  - generate_flows.py  Loads that checkpoint and streams synthetic flows
                        to InfluxDB + a local CSV. Run any number of
                        times against the same checkpoint, without
                        retraining.

  - flow_vae_model.py  The shared FlowVAE architecture both scripts
                        import, so their model definitions can't drift
                        out of sync with each other.

This file is intentionally left non-functional so it can't be run by
habit and silently duplicate work (or run against stale logic) alongside
the split scripts above.
"""

raise SystemExit(
    "EngineFlow.py has been split into train_vae.py and generate_flows.py "
    "- see the module docstring at the top of this file. Run those "
    "instead: `python train_vae.py` once, then `python generate_flows.py` "
    "any number of times."
)
