#!/usr/bin/env bash
# Entrypoint for the orchestrator container.
#
# Arguments replace the service with that Python command, run right away -
# e.g. the smoke test, which checks the LLM itself:
#   docker compose -f Docker/orchestrator.compose.yml run --rm orchestrator -m orchestrator.smoke_test
#
# Without arguments: waits for the LLM (unless the RAG stage is off), then
# starts the service, python -m orchestrator. Starting without the LLM is
# fine - the loop keeps predicting and the RAG stage reports "LLM server not
# reachable" until it appears.
set -euo pipefail

cd /app

if [ "$#" -gt 0 ]; then
    exec python "$@"
fi

OLLAMA_URL="${OLLAMA_URL:-http://ollama:11434/api/generate}"
OLLAMA_BASE="$(printf '%s' "$OLLAMA_URL" | sed -E 's#(https?://[^/]+).*#\1#')"

if [ "${ORCH_RAG_ENABLED:-1}" != "0" ]; then
    echo "[orchestrator] waiting for the LLM at ${OLLAMA_BASE} ..."
    for i in $(seq 1 60); do
        if curl -fsS "${OLLAMA_BASE}/api/tags" >/dev/null 2>&1; then
            echo "[orchestrator] LLM is reachable."
            break
        fi
        if [ "$i" -eq 60 ]; then
            echo "[orchestrator] WARNING: LLM not reachable after 5 minutes; starting anyway."
        fi
        sleep 5
    done
fi

exec python -m orchestrator
