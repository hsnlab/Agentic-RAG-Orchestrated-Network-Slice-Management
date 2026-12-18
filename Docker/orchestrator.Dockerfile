# syntax=docker/dockerfile:1
#
# Container for the orchestrator (orchestrator/): data generation -> GNN
# prediction -> RAG -> slice request, in a loop, with its REST API on 8000.
# Normally run with its LLM via Docker/orchestrator.compose.yml.
#
# Build from the REPO ROOT so the context has every folder it copies:
#
#   docker build -f Docker/orchestrator.Dockerfile -t orchestrator .
#
# Uses its own ignore file (orchestrator.Dockerfile.dockerignore): the shared
# .dockerignore excludes Engine/, which the flow generator lives in.
#
# Self-contained at runtime: the knowledge base and its embedding model are
# built into the image, so a VM behind a VPN needs no internet once it has the
# image - only the LLM container.
#
# Python 3.11 (not 3.12): scikit-fuzzy 0.4.2, the only released version,
# still imports the stdlib `imp` module removed in 3.12 - see
# predict_fused.Dockerfile.
FROM python:3.11-slim

# curl: the entrypoint probes the LLM. libgomp1: runtime lib torch/numpy expect.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg \
    HF_HOME=/app/.cache/huggingface \
    # chromadb would otherwise phone home on every start.
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Python deps first for layer caching: the GNN's and the RAG's pinned lists,
# plus the API, all through orchestrator/requirements.txt (whose -r paths are
# relative to it - hence the same layout under /tmp/req). torch comes from the
# CPU-only index, so no CUDA is pulled in.
COPY Docker/predict_fused.requirements.txt Docker/rag.requirements.txt /tmp/req/Docker/
COPY orchestrator/requirements.txt /tmp/req/orchestrator/requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/req/orchestrator/requirements.txt

# The repo layout the code's relative paths assume, under /app:
#   functions/skill.py, GNN/slice_classifier.py -> GNN/outputs/jsonpredictions
#   functions/retriever.py                        -> chroma_db/
#   functions/loader.py                           -> knowledge/
COPY functions/ /app/functions/
COPY knowledge/ /app/knowledge/

# Build the knowledge base now, with the chromadb that will query it (the
# repo's chroma_db/ was written by an incompatible build - see rag.Dockerfile).
# This also downloads the embedding model into HF_HOME, inside the image.
RUN mkdir -p /app/chroma_db \
    && cd /app/functions && python build_kb.py

# From here on, only the cached embedding model is used - no hub lookups that
# would stall on a VM without internet.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY GNN/ /app/GNN/
COPY Engine/ /app/Engine/
COPY orchestrator/ /app/orchestrator/
# The 5G datasets' flows, for ORCH_SOURCE=replay (GNN/datasets.py reads them
# from the repo root). VARIoT's CSV isn't in git - its traffic comes from the
# generator.
COPY 5g_nidd_benign.csv benign_labeled.csv /app/

COPY Docker/orchestrator.entrypoint.sh /app/entrypoint.sh
# Strip CRLF in case the script was checked out on Windows.
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/app/entrypoint.sh"]
