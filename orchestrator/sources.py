"""
Where new flows come from each cycle (ORCH_SOURCE). Whether the real data
system will push its flows or have them fetched isn't known yet, so both
are covered; until it exists, the generator (VARIoT) or a replay of the
model's dataset plays its part.
"""

import pandas as pd
import requests

from .settings import Settings


class GeneratorSource:
    """
    Stands in for the real data system: synthetic flows from the VAE
    generator (Engine/flow_generator.py), timestamped evenly between the
    previous fetch and now, so the buffer reads like a live capture.
    """
    name = "generator"

    def __init__(self, settings: Settings):
        from flow_generator import FlowGenerator
        self.generator = FlowGenerator(settings.vae_checkpoint)
        self.flows_per_cycle = settings.flows_per_cycle
        self.interval_seconds = settings.interval_seconds
        self._last_timestamp = None

    def fetch(self, n: int | None = None) -> pd.DataFrame:
        n = n or self.flows_per_cycle
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        start = self._last_timestamp
        if start is None or start >= now:
            # First fetch: spread the flows back from now at the steady-state rate.
            start = now - pd.Timedelta(seconds=self.interval_seconds * n / max(self.flows_per_cycle, 1))
        timestamps = pd.date_range(start, now, periods=n + 1)[1:]
        self._last_timestamp = timestamps[-1]
        return self.generator.generate(n, timestamps=timestamps)


class ReplaySource:
    """
    Stands in for a network the generator can't imitate: the real flows of
    the model's dataset (GNN/datasets.py, after its filters), or of
    ORCH_REPLAY_CSV, streamed in time order, flows_per_cycle at a time.

    Starts at ORCH_REPLAY_START (a fraction of the flows; default 0.9, the
    test period the model never trained on) and wraps around to that point
    at the end. Timestamps keep their real spacing, shifted so the first
    replayed flow is "now" and later laps carry on after the previous one -
    the buffer reads like a live capture of that network.
    """
    name = "replay"
    LAP_GAP = pd.Timedelta(seconds=1)

    def __init__(self, settings: Settings):
        from preprocessing import load_data, parse_timestamps, standardize_column_names
        if settings.replay_csv:
            flows = standardize_column_names(load_data(str(settings.replay_csv)))
            self.label = settings.replay_csv.name
        else:
            import datasets
            flows = datasets.get(settings.dataset).raw()
            self.label = f"dataset {settings.dataset}"
        ts = parse_timestamps(flows["Timestamp"])
        flows, ts = flows[ts.notna()], ts[ts.notna()]  # preprocessing drops these too
        order = ts.argsort(kind="stable")
        self.flows = flows.iloc[order].reset_index(drop=True)
        self.times = pd.Series(ts.iloc[order].to_numpy()).reset_index(drop=True)
        if len(self.flows) < 2:
            raise ValueError(f"replay: {self.label} has {len(self.flows)} flows")
        self.start = min(int(len(self.flows) * settings.replay_start), len(self.flows) - 1)
        self.pos = self.start
        self.flows_per_cycle = settings.flows_per_cycle
        self.shift = pd.Timestamp.now(tz="UTC").tz_localize(None) - self.times.iloc[self.start]
        self.laps = 0

    def fetch(self, n: int | None = None) -> pd.DataFrame:
        n = n or self.flows_per_cycle
        parts = []
        while n > 0:
            take = min(n, len(self.flows) - self.pos)
            part = self.flows.iloc[self.pos:self.pos + take].copy()
            part["Timestamp"] = self.times.iloc[self.pos:self.pos + take].to_numpy() + self.shift
            parts.append(part)
            self.pos += take
            n -= take
            if self.pos == len(self.flows):  # wrap: continue after the last replayed flow
                self.shift += self.times.iloc[-1] - self.times.iloc[self.start] + self.LAP_GAP
                self.pos = self.start
                self.laps += 1
        return pd.concat(parts, ignore_index=True)


class PullSource:
    """
    Polls an HTTP endpoint each cycle - for a real system that serves its
    flows. Expects a JSON list of flow records, or {"flows": [...]}, with
    the same columns a CICFlowMeter CSV export has (see POST /flows).
    """
    name = "pull"

    def __init__(self, settings: Settings):
        self.url = settings.pull_url
        self.timeout = settings.pull_timeout_seconds

    def fetch(self, n: int | None = None) -> pd.DataFrame:
        response = requests.get(self.url, timeout=self.timeout)
        response.raise_for_status()
        data = response.json()
        records = data.get("flows", []) if isinstance(data, dict) else data
        return pd.DataFrame.from_records(records)


class PushSource:
    """For a real system that pushes: flows only arrive through POST /flows."""
    name = "push"

    def __init__(self, settings: Settings):
        pass

    def fetch(self, n: int | None = None) -> None:
        return None


def make_source(settings: Settings):
    return {"generator": GeneratorSource, "replay": ReplaySource, "pull": PullSource,
            "push": PushSource}[settings.source](settings)
