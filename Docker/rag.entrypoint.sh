#!/usr/bin/env bash
# Entrypoint for the RAG service container.
#
# Pipeline inside this container:
#   1. functions/build_kb.py    - (re)build the ChromaDB knowledge base from
#      knowledge/*.json using the FIRST model in embedding_models.py
#      (BAAI/bge-base-en-v1.5). Built in-container so the DB is written by the
#      same chromadb version that queries it (the shipped chroma_db/ was
#      written by an incompatible build the installed bindings can't read).
#   2. GNN/slice_classifier.py  - reads each prediction JSON in the shared
#      jsonpredictions volume and appends a "slice_classifier" block
#      (recommended_slice + scores) in place. functions/skill.py requires
#      that block, so this MUST run before main.py.
#   3. GNN/slicefilter.py       - deletes prediction JSONs that are either
#      classified as "Other" (skill.py's SLICE_CONFIG only maps URLLC/eMBB)
#      or contain a zero-valued prediction, so main.py only sees usable
#      files. Runs AFTER slice_classifier.py.
#   4. functions/main.py        - the RAG entrypoint: retrieves knowledge
#      from ChromaDB, asks the LLM (ollama container) for the data rates,
#      calls the slice API, then deletes each consumed JSON.
#
# Waits for the ollama LLM container to be reachable first so the very
# first LLM call doesn't fail on a cold start.
set -euo pipefail

OLLAMA_URL="${OLLAMA_URL:-http://ollama:11434/api/generate}"
# Derive the ollama base (scheme://host:port) from OLLAMA_URL for the
# readiness probe.
OLLAMA_BASE="$(printf '%s' "$OLLAMA_URL" | sed -E 's#(https?://[^/]+).*#\1#')"

echo "[rag] building knowledge base (build_kb.py) ..."
python /app/functions/build_kb.py || {
    echo "[rag] build_kb.py failed" >&2
    exit 1
}

echo "[rag] waiting for ollama at ${OLLAMA_BASE} ..."
for i in $(seq 1 60); do
    if curl -fsS "${OLLAMA_BASE}/api/tags" >/dev/null 2>&1; then
        echo "[rag] ollama is reachable."
        break
    fi
    sleep 5
    if [ "$i" -eq 60 ]; then
        echo "[rag] WARNING: ollama not reachable after timeout; continuing anyway."
    fi
done

echo "[rag] enriching predictions with slice_classifier.py ..."
python /app/GNN/slice_classifier.py || {
    echo "[rag] slice_classifier.py failed" >&2
    exit 1
}

# slicefilter.py uses a CWD-relative path ("GNN/outputs/jsonpredictions"),
# so it must run from /app. It drops "Other"/zero-valued predictions.
echo "[rag] filtering predictions with slicefilter.py ..."
( cd /app && python /app/GNN/slicefilter.py ) || {
    echo "[rag] slicefilter.py failed" >&2
    exit 1
}

echo "[rag] running RAG main.py ..."
exec python /app/functions/main.py "$@"
