"""
REST API: watch the pipeline, read its results, feed it flows, steer the
loop. Interactive docs at /docs. Starting the app starts the loop.
"""

from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Body, FastAPI, HTTPException, Query

from .runner import Orchestrator
from .settings import Settings, load_settings


def _missing_columns(flows: pd.DataFrame) -> list[str]:
    """Columns the predictor needs that a pushed batch lacks - in the
    pipeline's own names; CICFlowMeter's short ones ("Src IP",
    "Flow Byts/s") are accepted too. Timestamp is optional."""
    from preprocessing import (CATEGORICAL_FEATURES, NUMERICAL_FEATURES, STRUCTURAL_COLUMNS,
                               standardize_column_names)
    present = set(standardize_column_names(flows.head(0)).columns)
    return [c for c in STRUCTURAL_COLUMNS + NUMERICAL_FEATURES + CATEGORICAL_FEATURES if c not in present]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    orch = Orchestrator(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        orch.start()
        yield
        orch.stop()

    app = FastAPI(
        title="Network slice orchestrator",
        version="1.0.0",
        description="Data intake -> GNN traffic prediction -> RAG slice recommendation, "
                    "running in a loop. See orchestrator/README.md.",
        lifespan=lifespan,
    )
    app.state.orchestrator = orch

    @app.get("/", summary="What this service is and where to look")
    def index():
        return {"service": "network slice orchestrator", "docs": "/docs", "status": "/status"}

    @app.get("/health", summary="Liveness check")
    def health():
        return {"status": "ok", "state": orch.state}

    @app.get("/status", summary="Loop state, buffer, model, RAG/LLM availability, last cycle")
    def status():
        return orch.status()

    @app.get("/predictions/latest", summary="The newest GNN prediction (same JSON as predict_fused.py)")
    def latest_predictions():
        if orch.latest_predictions is None:
            raise HTTPException(404, "No prediction yet - see /status")
        return orch.latest_predictions

    @app.get("/recommendations/latest", summary="The newest slice recommendations from the RAG")
    def latest_recommendations():
        if orch.latest_recommendations is None:
            raise HTTPException(404, "No slice recommendation yet - see /status")
        return orch.latest_recommendations

    @app.get("/history", summary="Summaries of the most recent cycles")
    def history(limit: int = Query(20, ge=1, le=200)):
        return list(orch.history)[-limit:]

    @app.get("/slice-requests", summary="Attach requests: recorded by the stand-in, or sent to the "
                                        "slice manager with its answers (ORCH_SLICE_API=live)")
    def slice_requests(limit: int = Query(20, ge=1, le=500)):
        return orch.slice_api.recent(limit)

    @app.post("/flows", summary="Push flow records into the buffer (for a real system that pushes)")
    def push_flows(flows: list[dict[str, Any]] = Body(
            ..., description="Flow records with the columns of a CICFlowMeter CSV export; "
                             "Timestamp is optional (arrival time is used)")):
        if not flows:
            raise HTTPException(422, "Empty flow list")
        df = pd.DataFrame.from_records(flows)
        missing = _missing_columns(df)
        if missing:
            raise HTTPException(422, {"error": "missing columns", "missing": missing})
        return {"accepted": orch.buffer.append(df), "buffered_flows": len(orch.buffer)}

    @app.post("/control/run-now", summary="Start the next cycle immediately")
    def run_now():
        orch.run_now()
        return {"scheduled": True}

    @app.post("/control/pause", summary="Stop starting new cycles (a running one finishes)")
    def pause():
        orch.pause()
        return {"state": orch.state}

    @app.post("/control/resume", summary="Resume the loop")
    def resume():
        orch.resume()
        return {"state": orch.state}

    return app
