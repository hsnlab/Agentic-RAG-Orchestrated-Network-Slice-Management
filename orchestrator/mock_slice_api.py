"""Stand-in for the slice-management system, which isn't set up yet."""

import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


class RecordingSliceAPI:
    """
    Drop-in for functions/slice_api.SliceAPI (same create_slice method) that
    records each attach request instead of sending it - SliceAPI posts to a
    public echo service, which a VM behind a VPN may not even reach. Used
    when ORCH_SLICE_API=mock; the requests show up at GET /slice-requests
    and in slice_requests.jsonl.
    """

    def __init__(self, log_path: Path, keep: int = 500):
        self.log_path = log_path
        self.requests = deque(maxlen=keep)
        self._lock = threading.Lock()

    def create_slice(self, request_json: dict) -> dict:
        entry = {
            "received_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "accepted",
            "mock": True,
            "request": request_json,
        }
        self._keep(entry)
        return entry

    def _keep(self, entry: dict):
        with self._lock:
            self.requests.append(entry)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    def recent(self, limit: int) -> list[dict]:
        with self._lock:
            return list(self.requests)[-limit:]
