"""
The two pipeline stages after data intake. Both call the project's own code
in-process - the GNN predictor, and the RAG chain exactly as the RAG
container runs it (Docker/rag.entrypoint.sh) - without changing it.
"""

import json
import os
import subprocess
import sys
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd
import requests
import torch

from . import ROOT
from .settings import Settings

# The RAG chain reads and consumes per-IP prediction files from here
# (functions/skill.py, GNN/slice_classifier.py and GNN/slicefilter.py all
# hard-code it).
PREDICTIONS_DIR = ROOT / "GNN" / "outputs" / "jsonpredictions"


class PredictionStage:
    """GNN forecast for every node active in the newest window of buffered
    flows: GNN/predict_fused.py (ORCH_PREDICTOR=fused) or
    GNN/predict_ahstgnn.py (ahstgnn). Both return the same result."""

    # Flows preprocessing may drop (duplicates, sparse rows) on top of the
    # model's window - predict_fused.py itself asks Influx for +100.
    MARGIN_FLOWS = 200
    TRAIN_SCRIPTS = {"fused": "GNN/train_fused.py", "ahstgnn": "GNN/train_ahstgnn.py"}

    def __init__(self, settings: Settings):
        if not settings.model_path.exists():
            raise FileNotFoundError(f"No trained model at {settings.model_path} (ORCH_MODEL_PATH) - "
                                    f"train one with {self.TRAIN_SCRIPTS[settings.predictor]}")
        ckpt = torch.load(settings.model_path, map_location="cpu", weights_only=False)
        kind = ckpt.get("predictor", "fused")
        if kind != settings.predictor:
            raise ValueError(f"{settings.model_path} is a {kind} checkpoint, but ORCH_PREDICTOR="
                             f"{settings.predictor} - set ORCH_MODEL_PATH or ORCH_PREDICTOR to match")
        self.settings = settings
        self.window_size = int(ckpt["window_size"])
        # The fused model reads one window; AHSTGNN also the windows before it.
        self.input_flows = int(ckpt.get("history_flows", self.window_size))
        self.min_flows = self.input_flows + self.MARGIN_FLOWS

    def run(self, flows: pd.DataFrame) -> dict:
        if self.settings.predictor == "ahstgnn":
            from predict_ahstgnn import predict
        else:
            from predict_fused import predict
        # "Slice" is generator metadata, not a capture column - drop it so
        # the input looks exactly like a CSV export.
        flows = flows.drop(columns=["Slice"], errors="ignore").tail(self.input_flows + self.window_size)
        return predict(save_path=str(self.settings.model_path),
                       lstm_checkpoint=str(self.settings.lstm_checkpoint), flows=flows)


class _SentRequests:
    """Stands in for skill.api during one RAG run: passes each attach
    request on and keeps it."""

    def __init__(self, api):
        self.api = api
        self.requests = []

    def create_slice(self, request_json: dict):
        result = self.api.create_slice(request_json)
        self.requests.append(request_json)
        return result


class RagStage:
    """
    Slice recommendation through the RAG chain, run as the RAG container
    runs it: write the per-IP prediction files, GNN/slice_classifier.py
    labels each one URLLC/eMBB/Other, GNN/slicefilter.py drops "Other" and
    zero-valued ones, then functions/skill.create_network_slice() aggregates
    per slice, retrieves knowledge, asks the LLM for the data rates and
    sends one attach request per slice to the slice API.
    """

    def __init__(self, settings: Settings, slice_api):
        self.settings = settings
        self.slice_api = slice_api
        # Attach requests the latest run sent. skill.py stops at the first
        # slice that fails, after the requests for the slices before it have
        # gone out - a failed run still reports those.
        self.sent = []

    def _skill(self):
        # The first import loads the knowledge base and the embedding model
        # (functions/llm_test.py builds its KnowledgeRetriever at import) -
        # once per process, so lazily: predictions keep flowing even when
        # the RAG side can't load.
        import skill
        # skill.py's own SliceAPI posts to a public echo service; it stays
        # only with ORCH_SLICE_API=passthrough.
        if self.settings.slice_api != "passthrough":
            skill.api = self.slice_api
        return skill

    def llm_status(self) -> dict:
        from config import OLLAMA_URL  # functions/config.py
        parts = urlsplit(OLLAMA_URL)
        try:
            requests.get(f"{parts.scheme}://{parts.netloc}/api/tags", timeout=2).raise_for_status()
            return {"url": OLLAMA_URL, "reachable": True}
        except requests.RequestException as e:
            return {"url": OLLAMA_URL, "reachable": False, "error": type(e).__name__}

    def run(self, prediction_result: dict) -> dict:
        from predict_fused import split_predictions
        import slice_classifier

        self.sent = []
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        for leftover in PREDICTIONS_DIR.glob("*.json"):  # from a cycle whose RAG step failed
            leftover.unlink()
        split_predictions(prediction_result, PREDICTIONS_DIR)
        written = len(list(PREDICTIONS_DIR.glob("*.json")))

        slice_classifier.process_all_files()
        classified = Counter(
            json.loads(p.read_text(encoding="utf-8")).get("slice_classifier", {}).get("recommended_slice")
            for p in PREDICTIONS_DIR.glob("*.json")
        )
        # slicefilter.py is a plain script with a CWD-relative path - run it
        # the way the RAG container does.
        subprocess.run([sys.executable, str(ROOT / "GNN" / "slicefilter.py")], cwd=ROOT, check=True,
                       capture_output=True, timeout=120,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        kept = len(list(PREDICTIONS_DIR.glob("*.json")))

        summary = {"predicted_nodes": written, "classified": dict(classified),
                   "kept_after_filter": kept, "recommendations": []}
        if kept == 0:
            return summary

        llm = self.llm_status()
        if not llm["reachable"]:
            raise RuntimeError(f"LLM server not reachable at {llm['url']} - is ollama running "
                               f"(OLLAMA_URL / OLLAMA_MODEL in .env)?")
        skill = self._skill()
        recorder = _SentRequests(skill.api)
        skill.api, self.sent = recorder, recorder.requests
        try:
            summary["recommendations"] = skill.create_network_slice(user_query=self.settings.user_query)
        finally:
            skill.api = recorder.api
        return summary
