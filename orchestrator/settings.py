"""
Settings, read once at startup from environment variables - or from the
project's .env file, so a VM only needs that one file edited.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from . import ROOT

# The question the RAG answers for every slice - functions/main.py's.
DEFAULT_USER_QUERY = """
Attach the UE to the slice.

Determine the appropriate usedDataRateUL and usedDataRateDL
from the traffic prediction and retrieved knowledge.
"""

SOURCES = ("generator", "replay", "push", "pull")
# The forecaster: "fused" (GNN/predict_fused.py, GNN+LSTM), "ahstgnn"
# (GNN/predict_ahstgnn.py) or "mgae" (GNN/predict_mgae.py, the NetFlow
# masked graph autoencoder). All write the same prediction files for the RAG.
PREDICTORS = ("fused", "ahstgnn", "mgae")
MODEL_FILES = {"fused": "trained_fused_model.pt", "ahstgnn": "ahstgnn_model.pt",
               "mgae": "mgae_model.pt"}
# The dataset the model was trained on picks the folder its checkpoints are
# in (GNN/datasets.model_dir): GNN/outputs/ for VARIoT, GNN/outputs/<name>/
# for the others - where GNN/train_*.py --dataset <name> saves them.
DEFAULT_DATASET = "variot"
# The VAE generator replays VARIoT only (Engine/train_vae.py).
GENERATOR_DATASET = "variot"


def model_dir(dataset: str) -> str:
    return "GNN/outputs" if dataset == "variot" else f"GNN/outputs/{dataset}"
SLICE_API_MODES = ("mock", "live", "passthrough")


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    # Where flows come from: "generator" (the VAE stands in for the real
    # system - VARIoT traffic), "replay" (the dataset's own flows, or
    # replay_csv's, streamed in time order), "push" (only POST /flows), or
    # "pull" (poll pull_url). Default: generator for VARIoT, replay otherwise.
    source: str
    replay_csv: Path | None
    # Where in the flows (a fraction) replay starts and wraps back to.
    replay_start: float
    pull_url: str | None
    pull_timeout_seconds: float
    interval_seconds: float
    flows_per_cycle: int
    # Flows generated before the first cycle; 0 = enough for one
    # prediction window right away.
    warmup_flows: int
    buffer_max_flows: int
    predictor: str
    dataset: str
    model_path: Path
    lstm_checkpoint: Path
    vae_checkpoint: Path
    rag_enabled: bool
    # Where attach requests go: "mock" records them locally; "live" sends
    # them to the slice manager at BASE_URL (read by functions/config.py);
    # "passthrough" leaves functions/slice_api.SliceAPI in charge, which
    # posts to a public echo service.
    slice_api: str
    user_query: str
    state_dir: Path


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    env = os.environ.get
    predictor = env("ORCH_PREDICTOR", "fused").strip().lower()
    if predictor not in PREDICTORS:
        raise ValueError(f"ORCH_PREDICTOR must be one of {PREDICTORS}, got {predictor!r}")
    dataset = env("ORCH_DATASET", DEFAULT_DATASET).strip().lower()
    folder = model_dir(dataset)

    settings = Settings(
        host=env("ORCH_HOST", "0.0.0.0"),
        port=int(env("ORCH_PORT", "8000")),
        # The generator only imitates VARIoT; any other dataset replays its own flows.
        source=env("ORCH_SOURCE", "generator" if dataset == GENERATOR_DATASET else "replay").strip().lower(),
        replay_csv=_path(env("ORCH_REPLAY_CSV")) if env("ORCH_REPLAY_CSV") else None,
        replay_start=float(env("ORCH_REPLAY_START", "0.9")),
        pull_url=env("ORCH_PULL_URL") or None,
        pull_timeout_seconds=float(env("ORCH_PULL_TIMEOUT_SECONDS", "10")),
        interval_seconds=float(env("ORCH_INTERVAL_SECONDS", "60")),
        flows_per_cycle=int(env("ORCH_FLOWS_PER_CYCLE", "300")),
        warmup_flows=int(env("ORCH_WARMUP_FLOWS", "0")),
        buffer_max_flows=int(env("ORCH_BUFFER_MAX_FLOWS", "20000")),
        predictor=predictor,
        dataset=dataset,
        model_path=_path(env("ORCH_MODEL_PATH", f"{folder}/{MODEL_FILES[predictor]}")),
        lstm_checkpoint=_path(env("ORCH_LSTM_CHECKPOINT", f"{folder}/lstm_weights.pt")),
        vae_checkpoint=_path(env("ORCH_VAE_CHECKPOINT", "Engine/vae_artifacts/vae_checkpoint.pt")),
        rag_enabled=_bool(env("ORCH_RAG_ENABLED", "1")),
        slice_api=env("ORCH_SLICE_API", "mock").strip().lower(),
        user_query=env("ORCH_USER_QUERY", DEFAULT_USER_QUERY),
        state_dir=_path(env("ORCH_STATE_DIR", "orchestrator/runs")),
    )

    if settings.source not in SOURCES:
        raise ValueError(f"ORCH_SOURCE must be one of {SOURCES}, got {settings.source!r}")
    if not 0 <= settings.replay_start < 1:
        raise ValueError(f"ORCH_REPLAY_START must be in [0, 1), got {settings.replay_start}")
    if settings.source == "pull" and not settings.pull_url:
        raise ValueError("ORCH_SOURCE=pull needs ORCH_PULL_URL - the endpoint to poll for flows")
    if settings.slice_api not in SLICE_API_MODES:
        raise ValueError(f"ORCH_SLICE_API must be one of {SLICE_API_MODES}, got {settings.slice_api!r}")
    # functions/config.py falls back to the VITAL-5G Slice Inventory (DEV),
    # but /sliceUE/attach is served by the testbed's local Slice Plugin.
    if settings.slice_api == "live" and not env("BASE_URL"):
        raise ValueError("ORCH_SLICE_API=live needs BASE_URL - the address of the testbed's slice "
                         "manager (its local Slice Plugin, which serves /sliceUE/attach); on the "
                         "OTE testbed BASE_URL=http://10.10.10.35:8080")
    return settings
