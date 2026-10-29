"""
Where new flows come from each cycle (ORCH_SOURCE). Whether the real data
system will push its flows or have them fetched isn't known yet, so both
are covered; until it exists, the generator plays its part.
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
    return {"generator": GeneratorSource, "pull": PullSource, "push": PushSource}[settings.source](settings)
