"""The pipeline loop: one cycle every ORCH_INTERVAL_SECONDS, on a background thread."""

import json
import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone

from .flow_buffer import FlowBuffer
from .mock_slice_api import RecordingSliceAPI
from .settings import GENERATOR_DATASET, Settings
from .slice_manager import SliceManagerAPI
from .sources import make_source
from .stages import PredictionStage, RagStage

log = logging.getLogger("orchestrator")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _StageFailed(Exception):
    pass


class Orchestrator:
    """
    Runs data intake -> GNN prediction -> RAG slice recommendation in a
    loop. Every cycle is recorded (GET /history, history.jsonl in the state
    dir). A failing stage is recorded and the loop carries on - the next
    cycle simply tries again; a failed intake doesn't stop a prediction on
    the flows already buffered.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        self.buffer = FlowBuffer(settings.buffer_max_flows)
        requests_log = settings.state_dir / "slice_requests.jsonl"
        self.slice_api = (SliceManagerAPI(requests_log) if settings.slice_api == "live"
                          else RecordingSliceAPI(requests_log))
        self.prediction = PredictionStage(settings)
        self.rag = RagStage(settings, self.slice_api)
        self.source = make_source(settings)

        self.cycle = 0
        self.state = "created"
        self.paused = False
        self.started_at = None
        self.history = deque(maxlen=200)
        self.latest_predictions = None
        self.latest_recommendations = None

        self._history_path = settings.state_dir / "history.jsonl"
        self._cycle_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    # ---------------- lifecycle ----------------

    def start(self):
        self.started_at = _now()
        log.info("Predictor %s, trained on %s (%s)", self.settings.predictor, self.settings.dataset,
                 self.settings.model_path)
        if self.source.name == "generator" and self.settings.dataset != GENERATOR_DATASET:
            log.warning("ORCH_SOURCE=generator replays %s traffic, but the model was trained on %s - "
                        "its predictions won't mean much; feed it that network's flows "
                        "(ORCH_SOURCE=replay, push or pull)", GENERATOR_DATASET, self.settings.dataset)
        if self.source.name == "replay":
            log.info("Replaying %s from flow %d of %d", self.source.label, self.source.start,
                     len(self.source.flows))
        if self.settings.slice_api == "live":
            log.info("Attach requests go to the slice manager at %s", self.slice_api.url)
        self._thread = threading.Thread(target=self._loop, name="orchestrator-loop", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0):
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)
        self.state = "stopped"

    def run_now(self):
        self._wake.set()

    def pause(self):
        self.paused = True
        self.state = "paused"

    def resume(self):
        self.paused = False
        self.state = "running"
        self._wake.set()

    def _loop(self):
        self.state = "warming_up"
        self._warm_up()
        self.state = "paused" if self.paused else "running"
        while not self._stop.is_set():
            if not self.paused:
                self.run_cycle()
            self._wake.wait(self.settings.interval_seconds)
            self._wake.clear()

    def _warm_up(self):
        """Generate one prediction window up front, so the first cycle
        doesn't wait several intervals for flows - from the generator or the
        replay. Other sources start empty."""
        if self.source.name not in ("generator", "replay"):
            return
        n = self.settings.warmup_flows or self.prediction.min_flows
        try:
            self.buffer.append(self.source.fetch(n))
            log.info("Warm-up: %d flows from the %s", n, self.source.name)
        except Exception:
            log.exception("Warm-up generation failed - cycles will fill the buffer instead")

    # ---------------- one cycle ----------------

    def run_cycle(self) -> dict:
        with self._cycle_lock:
            self.cycle += 1
            record = {"cycle": self.cycle, "started_at": _now(), "status": "ok", "stages": {}}
            t0 = time.perf_counter()
            try:
                self._run_stages(record)
            except _StageFailed:
                record["status"] = "error"
            record["seconds"] = round(time.perf_counter() - t0, 2)
            self._record(record)
            return record

    def _run_stages(self, record: dict):
        new = self._stage(record, "ingest", lambda: self.buffer.append(self.source.fetch()), fatal=False)
        record["stages"]["ingest"].update(new_flows=new or 0, buffered_flows=len(self.buffer))

        if len(self.buffer) < self.prediction.min_flows:
            record["status"] = "waiting_for_flows"
            record["note"] = (f"{len(self.buffer)} of the {self.prediction.min_flows} flows "
                              f"a prediction window needs")
            return

        result = self._stage(record, "predict", lambda: self.prediction.run(self.buffer.latest()))
        self.latest_predictions = {"cycle": self.cycle, "created_at": _now(), **result}
        record["stages"]["predict"].update(nodes=len(result["predictions"]),
                                           input_warnings=result.get("input_warnings"))

        if not self.settings.rag_enabled:
            return
        try:
            rag = self._stage(record, "rag", lambda: self.rag.run(result))
        except _StageFailed:
            if self.rag.sent:
                record["stages"]["rag"]["sent_before_error"] = self.rag.sent
            raise
        self.latest_recommendations = {"cycle": self.cycle, "created_at": _now(), **rag}
        record["stages"]["rag"].update(
            classified=rag["classified"],
            kept_after_filter=rag["kept_after_filter"],
            slices=[{"slice": r["recommended_slice"],
                     "nodes": r["source_flow_count"],
                     "usedDataRateUL": r["request"].get("usedDataRateUL"),
                     "usedDataRateDL": r["request"].get("usedDataRateDL")}
                    for r in rag["recommendations"]],
        )

    def _stage(self, record: dict, name: str, fn, fatal: bool = True):
        t = time.perf_counter()
        try:
            out = fn()
        except Exception as e:
            log.exception("Cycle %d: %s stage failed", self.cycle, name)
            record["stages"][name] = {"seconds": round(time.perf_counter() - t, 2),
                                      "error": f"{type(e).__name__}: {e}"}
            if fatal:
                raise _StageFailed from e
            record["status"] = "degraded"
            return None
        record["stages"][name] = {"seconds": round(time.perf_counter() - t, 2)}
        return out

    def _record(self, record: dict):
        self.history.append(record)
        with open(self._history_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        log.info("Cycle %d: %s in %.1fs", record["cycle"], record["status"], record["seconds"])

    # ---------------- status ----------------

    def status(self) -> dict:
        live = self.settings.rag_enabled and self.settings.slice_api == "live"
        return {
            "state": self.state,
            "started_at": self.started_at,
            "cycle": self.cycle,
            "interval_seconds": self.settings.interval_seconds,
            "source": self.source.name,
            "buffer": {"flows": len(self.buffer),
                       "max_flows": self.buffer.max_flows,
                       "total_received": self.buffer.total_received,
                       "needed_for_prediction": self.prediction.min_flows},
            "model": {"predictor": self.settings.predictor, "dataset": self.settings.dataset,
                      "path": str(self.settings.model_path),
                      "window_size": self.prediction.window_size},
            "rag": {"enabled": self.settings.rag_enabled,
                    "slice_api": self.settings.slice_api,
                    "llm": self.rag.llm_status() if self.settings.rag_enabled else None,
                    "slice_manager": self.slice_api.status() if live else None},
            "last_cycle": self.history[-1] if self.history else None,
        }
