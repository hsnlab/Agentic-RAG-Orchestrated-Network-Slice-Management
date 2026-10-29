"""The newest flows, held in memory - no database to set up on the VM."""

import threading

import pandas as pd


class FlowBuffer:
    """
    The last max_flows flow records from every source, oldest dropped first.
    Thread-safe: the pipeline loop reads it while sources and POST /flows
    append to it. Flows without a Timestamp get the time they arrived.
    """

    def __init__(self, max_flows: int):
        self.max_flows = max_flows
        self.total_received = 0
        self._flows = pd.DataFrame()
        self._lock = threading.Lock()

    def append(self, flows: pd.DataFrame) -> int:
        if flows is None or flows.empty:
            return 0
        flows = flows.copy()
        if "Timestamp" not in flows.columns:
            flows["Timestamp"] = pd.Timestamp.now(tz="UTC").tz_localize(None)
        with self._lock:
            self._flows = pd.concat([self._flows, flows], ignore_index=True).tail(self.max_flows)
            self.total_received += len(flows)
        return len(flows)

    def latest(self, n: int | None = None) -> pd.DataFrame:
        with self._lock:
            return (self._flows if n is None else self._flows.tail(n)).copy()

    def __len__(self) -> int:
        with self._lock:
            return len(self._flows)
