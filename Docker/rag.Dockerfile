# syntax=docker/dockerfile:1
#
# Container for the RAG service (functions/main.py).
#
# Build from the REPO ROOT so the context has functions/, GNN/, knowledge/
# and chroma_db/:
#
#   docker build -f Docker/rag.Dockerfile -t rag-service .
#
# Intended to run via Docker/stack.compose.yml together with the ollama
# LLM container and (optionally) predict-fused.
FROM python:3.11-slim

# curl: used by the entrypoint to probe ollama readiness.
# libgomp1: runtime lib that torch / numpy wheels expect.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # SentenceTransformer downloads the embedding model at runtime; cache it
    # in a stable location that can be persisted via a volume.
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

COPY Docker/rag.requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements.txt

# Preserve the repo layout the code assumes via relative paths:
#   functions/skill.py          -> <root>/GNN/outputs/jsonpredictions
#   functions/retriever.py      -> <root>/chroma_db
#   functions/loader.py         -> <root>/knowledge
#   GNN/slice_classifier.py     -> GNN/outputs/jsonpredictions
COPY functions/ /app/functions/
COPY knowledge/ /app/knowledge/
# The ChromaDB is REBUILT at startup from knowledge/ by build_kb.py (the
# shipped chroma_db/ was written by an incompatible chromadb build), so only
# create the empty, writable target directory here instead of copying it.
RUN mkdir -p /app/chroma_db
# Classifier + filter scripts from GNN/ (numpy-only); the jsonpredictions dir
# itself comes from the shared volume at runtime.
#   slice_classifier.py uses __file__-relative paths (run from anywhere)
#   slicefilter.py uses a CWD-relative path "GNN/outputs/jsonpredictions",
#     so the entrypoint runs it from /app (see rag.entrypoint.sh).
COPY GNN/slice_classifier.py /app/GNN/slice_classifier.py
COPY GNN/slicefilter.py /app/GNN/slicefilter.py

COPY Docker/rag.entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

# main.py imports its siblings as top-level modules (from skill import ...),
# so run from inside functions/.
WORKDIR /app/functions

ENTRYPOINT ["/app/entrypoint.sh"]
