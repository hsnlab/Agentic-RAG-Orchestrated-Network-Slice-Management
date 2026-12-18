import os

BASE_URL = os.environ.get("BASE_URL", "http://172.28.18.101:8080")

# Defaults to localhost for running the script directly on a host; in the
# compose stack this is overridden (via the OLLAMA_URL env var) to the
# ollama service name - http://ollama:11434/api/generate - so the RAG
# container can reach the LLM container over the compose network.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")

MODEL = os.environ.get("OLLAMA_MODEL", "mistral")