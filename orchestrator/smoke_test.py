"""
orchestrator.smoke_test
========================
One quick pass through everything the orchestrator needs, each step
reported PASS / WARN / FAIL / SKIP with what went wrong - run it after
setting up a machine (e.g. the VM), before leaving the service running:

    python -m orchestrator.smoke_test             # everything, with the real LLM
    python -m orchestrator.smoke_test --stub-llm  # no LLM on this machine

Checks settings and model files, flow generation, GNN prediction, the LLM
server and knowledge base, the RAG chain through to a slice request, the
slice manager's port (with ORCH_SLICE_API=live - no attach request is
sent), and the REST API on a free local port with the loop running.
--stub-llm replaces only the LLM's answer, so the rest of the RAG chain
still runs - and says that the LLM call itself was not tested.

Exit code 0 when nothing failed. Uses a temporary state dir, and puts
GNN/outputs/jsonpredictions back the way it found it.
"""

import argparse
import dataclasses
import io
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from urllib.parse import urlsplit

import requests

from . import ROOT
from .settings import load_settings


class Skip(Exception):
    """A check that can't run here - reported, but not a failure."""


class Warn(str):
    """A passing check's detail that still needs a look."""


@contextmanager
def preserved(folder: Path):
    """Put the folder's files back as they were afterwards - the RAG chain
    clears and consumes GNN/outputs/jsonpredictions."""
    saved = {p.name: p.read_bytes() for p in folder.glob("*.json")} if folder.exists() else {}
    try:
        yield
    finally:
        for p in folder.glob("*.json"):
            p.unlink()
        for name, data in saved.items():
            (folder / name).write_bytes(data)


def stub_llm():
    """Stand-in for functions/llm_test.generate_attach_request (which needs
    ollama): data rates derived from the aggregated prediction, validated
    by the real request model (functions/models.py)."""
    from models import SliceUEAttachRequest

    def generate_attach_request(user_query, traffic_data, imsi, slice_id, top_k=12):
        p = traffic_data["prediction"]
        data = {"imsi": imsi, "sliceId": slice_id,
                "usedDataRateUL": int(min(max(p.get("total_bwd_bytes", 0) / 100, 1), 10000)),
                "usedDataRateDL": int(min(max(p.get("total_fwd_bytes", 0) / 100, 1), 20000))}
        return SliceUEAttachRequest.model_validate(data).model_dump()

    sys.modules["llm_test"] = types.SimpleNamespace(generate_attach_request=generate_attach_request)


# Which check produces each piece of shared state - for readable skip reasons.
PRODUCED_BY = {"settings": "settings", "prediction": "model files", "flows": "flow generation",
               "result": "GNN prediction", "llm": "LLM server", "kb": "knowledge base"}


class SmokeTest:
    def __init__(self, stub: bool, state_dir: Path):
        self.stub = stub
        self.state_dir = state_dir
        self.ctx = {}
        self.results = []

    def check(self, name: str, fn):
        """Run one check with the pipeline's own output captured - shown
        only when the check fails."""
        out = io.StringIO()
        t = time.perf_counter()
        try:
            with redirect_stdout(out), redirect_stderr(out):
                detail = fn()
            status = "WARN" if isinstance(detail, Warn) else "PASS"
        except Skip as s:
            status, detail = "SKIP", str(s)
        except Exception as e:
            status, detail = "FAIL", f"{type(e).__name__}: {e}"
        self.results.append(status)
        print(f"  {status:<4}  {name:<20} {detail}  ({time.perf_counter() - t:.1f}s)", flush=True)
        if status == "FAIL":
            for line in out.getvalue().strip().splitlines()[-12:]:
                print(f"          | {line}")

    def need(self, *keys):
        missing = [f"'{PRODUCED_BY[k]}'" for k in keys if k not in self.ctx]
        if missing:
            raise Skip(f"needs {' and '.join(missing)} to pass first")

    # ---------------- checks ----------------

    def settings(self):
        s = dataclasses.replace(load_settings(), state_dir=self.state_dir)
        self.ctx["settings"] = s
        detail = (f"predictor={s.predictor}, dataset={s.dataset}, source={s.source}, "
                  f"RAG {'on' if s.rag_enabled else 'off'}, slice API={s.slice_api}")
        from .settings import GENERATOR_DATASET
        if s.source == "generator" and s.dataset != GENERATOR_DATASET:
            return Warn(f"{detail} - the generator makes {GENERATOR_DATASET} traffic, not "
                        f"{s.dataset}'s; ORCH_SOURCE=replay (the default for {s.dataset}), "
                        f"push or pull feed it that network's flows")
        return detail

    def model_files(self):
        self.need("settings")
        s = self.ctx["settings"]
        # Only the fused model has an LSTM.
        needed = (s.model_path, s.vae_checkpoint) + ((s.lstm_checkpoint,) if s.predictor == "fused" else ())
        missing = [str(p) for p in needed if not p.exists()]
        from .stages import PredictionStage
        if missing:
            hint = f" - {PredictionStage.train_hint(s)}" if str(s.model_path) in missing else ""
            raise FileNotFoundError(f"missing: {missing}{hint}")
        self.ctx["prediction"] = PredictionStage(s)
        models = {"fused": "GNN, LSTM", "ahstgnn": "AHSTGNN", "mgae": "NetFlow MGAE"}[s.predictor]
        return (f"{models} and VAE checkpoints present (window {self.ctx['prediction'].window_size} "
                f"flows, reads {self.ctx['prediction'].min_flows})")

    def generation(self):
        self.need("settings", "prediction")
        from .api import _missing_columns
        from .sources import GeneratorSource, ReplaySource
        s = self.ctx["settings"]
        # The replay when it is the source; the generator for every other
        # source (push and pull have no flows of their own to test with).
        source = ReplaySource(s) if s.source == "replay" else GeneratorSource(s)
        n = self.ctx["prediction"].min_flows
        flows = source.fetch(n)
        missing = _missing_columns(flows)
        if len(flows) != n or missing:
            raise ValueError(f"{len(flows)} of {n} flows, missing columns {missing}")
        self.ctx["flows"] = flows
        ip = "Src IP" if "Src IP" in flows else "Source IP"
        origin = f"replayed from {source.label}" if source.name == "replay" else "generated"
        return f"{n} flows {origin}, from {flows[ip].nunique()} source IPs"

    def prediction(self):
        self.need("prediction", "flows")
        result = self.ctx["prediction"].run(self.ctx["flows"])
        nodes = len(result["predictions"])
        if nodes == 0:
            raise RuntimeError("no node got a prediction")
        self.ctx["result"] = result
        warnings = result.get("input_warnings")
        if warnings:
            return Warn(f"{nodes} nodes, but inputs outside the training range: "
                        f"{[w['feature'] for w in warnings]}")
        return f"{nodes} nodes, inputs inside the training range"

    def llm_server(self):
        self.need("settings")
        if not self.ctx["settings"].rag_enabled:
            raise Skip("RAG disabled (ORCH_RAG_ENABLED=0)")
        if self.stub:
            raise Skip("stubbed (--stub-llm) - the real LLM call is NOT tested")
        from config import MODEL, OLLAMA_URL  # functions/config.py
        parts = urlsplit(OLLAMA_URL)
        try:
            tags = requests.get(f"{parts.scheme}://{parts.netloc}/api/tags", timeout=5)
            tags.raise_for_status()
        except requests.RequestException as e:
            raise ConnectionError(f"not reachable at {OLLAMA_URL} ({type(e).__name__}) - is ollama running?")
        names = [m.get("name", "") for m in tags.json().get("models", [])]
        if not any(n == MODEL or n.startswith(f"{MODEL}:") for n in names):
            raise LookupError(f"model '{MODEL}' not pulled (have {names}) - run: ollama pull {MODEL}")
        self.ctx["llm"] = True
        return f"{OLLAMA_URL}, model '{MODEL}' available"

    def knowledge_base(self):
        config = ROOT / "chroma_db" / "current_config.json"
        if not config.exists():
            raise FileNotFoundError(f"no {config} - run: python functions/build_kb.py")
        if self.stub:
            raise Skip("files present; not loaded with --stub-llm")
        self.need("llm")
        import llm_test  # builds the KnowledgeRetriever: embedding model + ChromaDB collection
        count = llm_test.retriever.collection.count()
        if count == 0:
            raise RuntimeError("the knowledge base is empty - run: python functions/build_kb.py")
        self.ctx["kb"] = True
        return f"{count} documents loaded"

    def rag(self):
        self.need("settings", "result")
        s = self.ctx["settings"]
        if not s.rag_enabled:
            raise Skip("RAG disabled (ORCH_RAG_ENABLED=0)")
        from .mock_slice_api import RecordingSliceAPI
        from .stages import PREDICTIONS_DIR, RagStage
        if self.stub:
            stub_llm()
        else:
            self.need("llm", "kb")
        api = RecordingSliceAPI(self.state_dir / "slice_requests.jsonl")
        rag = RagStage(s, api)
        if self.stub:
            rag.llm_status = lambda: {"url": "stub", "reachable": True}
        with preserved(PREDICTIONS_DIR):
            summary = rag.run(self.ctx["result"])
        recs = summary["recommendations"]
        if not recs and summary["kept_after_filter"] == 0 and summary["predicted_nodes"]:
            # The chain ran; the classifier just found no URLLC/eMBB node
            # worth a slice in these flows (common in short 5G windows).
            return Warn(f"classified {summary['classified']}, none left after slicefilter - so no "
                        f"slice request this time; retrieval, LLM and slice request NOT exercised")
        if not recs:
            raise RuntimeError(f"no slice request made: {summary['kept_after_filter']} of "
                               f"{summary['predicted_nodes']} nodes left after slicefilter "
                               f"({summary['classified']})")
        made = "; ".join(f"{r['recommended_slice']} ({r['source_flow_count']} nodes) -> "
                         f"UL {r['request']['usedDataRateUL']} / DL {r['request']['usedDataRateDL']}"
                         for r in recs)
        where = ("sent to functions/slice_api.SliceAPI" if s.slice_api == "passthrough"
                 else f"{len(api.recent(100))} recorded by the stand-in, not sent")
        return f"{made}; {where}" + (" [LLM stubbed]" if self.stub else "")

    def slice_manager(self):
        self.need("settings")
        s = self.ctx["settings"]
        if not s.rag_enabled:
            raise Skip("RAG disabled (ORCH_RAG_ENABLED=0)")
        if s.slice_api != "live":
            raise Skip(f"ORCH_SLICE_API={s.slice_api} - nothing goes to the slice manager")
        from .slice_manager import SliceManagerAPI
        reach = SliceManagerAPI(self.state_dir / "slice_manager.jsonl").status()
        if not reach["reachable"]:
            raise ConnectionError(f"not reachable at {reach['url']} ({reach['error']}) - "
                                  f"check BASE_URL in .env")
        return f"{reach['url']} takes connections (no attach request sent)"

    def rest_api(self):
        self.need("settings", "flows")
        import uvicorn
        from .api import create_app

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # Ingest + predict only: the RAG chain was just checked on its own.
        s = dataclasses.replace(self.ctx["settings"], host="127.0.0.1", port=port, rag_enabled=False,
                                interval_seconds=3600, state_dir=self.state_dir / "api")
        server = uvicorn.Server(uvicorn.Config(create_app(s), host=s.host, port=port, log_level="warning"))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            self._wait(lambda: requests.get(f"{base}/health", timeout=2).ok, 60, "the API to come up")
            self._wait(lambda: requests.get(f"{base}/status", timeout=10).json()["last_cycle"], 180,
                       "the first cycle")
            cycle = requests.get(f"{base}/status", timeout=10).json()["last_cycle"]
            if cycle["status"] != "ok":
                raise RuntimeError(f"first cycle ended '{cycle['status']}': {cycle['stages']}")
            preds = requests.get(f"{base}/predictions/latest", timeout=10)
            if preds.status_code != 200 or not preds.json()["predictions"]:
                raise RuntimeError(f"GET /predictions/latest -> {preds.status_code}")
            # Replayed captures can hold inf/NaN, which JSON can't carry.
            records = (self.ctx["flows"].head(2).drop(columns=["Timestamp", "Slice"], errors="ignore")
                       .replace([float("inf"), float("-inf")], float("nan")).astype(object)
                       .where(lambda f: f.notna(), None).to_dict(orient="records"))
            ok = requests.post(f"{base}/flows", json=records, timeout=10).status_code
            bad = requests.post(f"{base}/flows", json=[{"Src IP": "10.0.0.1"}], timeout=10).status_code
            if (ok, bad) != (200, 422):
                raise RuntimeError(f"POST /flows: valid -> {ok} (want 200), invalid -> {bad} (want 422)")
            for path in ("/history", "/docs"):
                code = requests.get(base + path, timeout=10).status_code
                if code != 200:
                    raise RuntimeError(f"GET {path} -> {code}")
        finally:
            server.should_exit = True
            thread.join(30)
        return f"first cycle ok, predictions, history, docs, POST /flows 200 / 422 (port {port})"

    @staticmethod
    def _wait(condition, seconds: float, what: str):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                if condition():
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError(f"waited {seconds:.0f}s for {what}")


def main():
    parser = argparse.ArgumentParser(description="Check every stage of the orchestrator once.")
    parser.add_argument("--stub-llm", action="store_true",
                        help="Replace only the LLM's answer (for machines without ollama); "
                             "the real LLM call is then not tested.")
    args = parser.parse_args()

    print(f"Orchestrator smoke test{' (LLM stubbed)' if args.stub_llm else ''}", flush=True)
    state_dir = Path(tempfile.mkdtemp(prefix="orchestrator_smoke_"))
    test = SmokeTest(args.stub_llm, state_dir)
    try:
        test.check("settings", test.settings)
        test.check("model files", test.model_files)
        test.check("flow generation", test.generation)
        test.check("GNN prediction", test.prediction)
        test.check("LLM server", test.llm_server)
        test.check("knowledge base", test.knowledge_base)
        test.check("RAG + slice request", test.rag)
        test.check("slice manager", test.slice_manager)
        test.check("REST API", test.rest_api)
    finally:
        shutil.rmtree(state_dir, ignore_errors=True)

    failed = test.results.count("FAIL")
    counts = ", ".join(f"{test.results.count(s)} {s}" for s in ("PASS", "WARN", "SKIP", "FAIL")
                       if test.results.count(s))
    print(f"\n{'FAILED' if failed else 'OK'}: {counts}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
