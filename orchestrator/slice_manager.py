"""The real slice manager, for ORCH_SLICE_API=live."""

import socket
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests

from .mock_slice_api import RecordingSliceAPI

# The endpoint the RAG's knowledge base describes (knowledge/api/endpoint.json).
ATTACH_PATH = "/sliceUE/attach"
TIMEOUT_SECONDS = 30  # as functions/slice_api.py


class SliceManagerAPI(RecordingSliceAPI):
    """
    Drop-in for functions/slice_api.SliceAPI that POSTs each attach request
    to the slice manager at BASE_URL (set in .env) - SliceAPI itself posts
    to a public echo service. The slice manager answers 200 when the UE is
    attached and 501 when not (VITAL-5G slice inventory docs). Each request
    is kept with its answer, at GET /slice-requests and in
    slice_requests.jsonl, like the stand-in's.
    """

    def __init__(self, log_path: Path, keep: int = 500):
        super().__init__(log_path, keep)
        # Imported here: functions/config.py reads BASE_URL once, and
        # load_settings() has to have loaded .env by then.
        from config import BASE_URL
        self.url = BASE_URL.rstrip("/") + ATTACH_PATH

    def create_slice(self, request_json: dict) -> dict:
        entry = {
            "sent_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "url": self.url,
            "request": request_json,
        }
        try:
            response = requests.post(self.url, json=request_json, timeout=TIMEOUT_SECONDS)
            entry["status_code"] = response.status_code
            try:
                entry["response"] = response.json()
            except ValueError:
                entry["response"] = response.text
            # As with SliceAPI, skill.py stops at the first refused request.
            response.raise_for_status()
        except requests.RequestException as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            self._keep(entry)
        return entry

    def status(self) -> dict:
        """Whether the slice manager's port takes a connection - no request
        is sent."""
        parts = urlsplit(self.url)
        port = parts.port or (443 if parts.scheme == "https" else 80)
        try:
            with socket.create_connection((parts.hostname, port), timeout=2):
                return {"url": self.url, "reachable": True}
        except OSError as e:
            return {"url": self.url, "reachable": False, "error": str(e) or type(e).__name__}
