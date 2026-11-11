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

SOURCES = ("generator", "push", "pull")
# The forecaster: "fused" (GNN/predict_fused.py, GNN+LSTM) or "ahstgnn"
# (GNN/predict_ahstgnn.py, trained with GNN/train_ahstgnn.py). Both write
# the same prediction files for the RAG.
PREDICTORS = ("fused", "ahstgnn")
DEFAULT_MODEL_PATHS = {"fused": "GNN/outputs/trained_fused_model.pt",
                       "ahstgnn": "GNN/outputs/ahstgnn_model.pt"}
SLICE_API_MODES = ("mock", "live", "passthrough")


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    # Where flows come from: "generator" (the VAE stands in for the real
    # system), "push" (only POST /flows), or "pull" (poll pull_url).
    source: str
    pull_url: str | None
    pull_timeout_seconds: float
    interval_seconds: float
    flows_per_cycle: int
    # Flows generated before the first cycle; 0 = enough for one
    # prediction window right away.
    warmup_flows: int
    buffer_max_flows: int
    predictor: str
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

    settings = Settings(
        host=env("ORCH_HOST", "0.0.0.0"),
        port=int(env("ORCH_PORT", "8000")),
        source=env("ORCH_SOURCE", "generator").strip().lower(),
        pull_url=env("ORCH_PULL_URL") or None,
        pull_timeout_seconds=float(env("ORCH_PULL_TIMEOUT_SECONDS", "10")),
        interval_seconds=float(env("ORCH_INTERVAL_SECONDS", "60")),
        flows_per_cycle=int(env("ORCH_FLOWS_PER_CYCLE", "300")),
        warmup_flows=int(env("ORCH_WARMUP_FLOWS", "0")),
        buffer_max_flows=int(env("ORCH_BUFFER_MAX_FLOWS", "20000")),
        predictor=predictor,
        model_path=_path(env("ORCH_MODEL_PATH", DEFAULT_MODEL_PATHS[predictor])),
        lstm_checkpoint=_path(env("ORCH_LSTM_CHECKPOINT", "GNN/outputs/lstm_weights.pt")),
        vae_checkpoint=_path(env("ORCH_VAE_CHECKPOINT", "Engine/vae_artifacts/vae_checkpoint.pt")),
        rag_enabled=_bool(env("ORCH_RAG_ENABLED", "1")),
        slice_api=env("ORCH_SLICE_API", "mock").strip().lower(),
        user_query=env("ORCH_USER_QUERY", DEFAULT_USER_QUERY),
        state_dir=_path(env("ORCH_STATE_DIR", "orchestrator/runs")),
    )

    if settings.source not in SOURCES:
        raise ValueError(f"ORCH_SOURCE must be one of {SOURCES}, got {settings.source!r}")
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
