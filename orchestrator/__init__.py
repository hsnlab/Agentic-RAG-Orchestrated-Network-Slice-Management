"""
orchestrator
=============
One long-running service that drives the whole pipeline on its own, and a
REST API to watch and feed it:

    data source --> flow buffer --> GNN prediction --> RAG --> slice request
    (generator,     (in memory,     (GNN/predict_      (slice_classifier,
     POST /flows,    newest N)       fused.py)          slicefilter, skill:
     or a puller)                                       retrieval + LLM)

Start it once (`python -m orchestrator`, see README.md) and it keeps
cycling: every ORCH_INTERVAL_SECONDS it takes in new flows, predicts the
next horizon for every active node, and turns the predictions into slice
attach requests through the RAG chain - the same code the Docker stack
runs, called in-process instead of glued together through files.

The modules it drives (GNN/, Engine/, functions/) import their siblings as
top-level modules, so their folders go on sys.path here, before anything
else in the package imports them.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

for _sub in ("functions", "Engine", "GNN"):
    _path = str(ROOT / _sub)
    if _path not in sys.path:
        sys.path.insert(0, _path)
