from pathlib import Path

# A projekt gyökere a functions mappa szülőkönyvtára.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHROMA_PATH = PROJECT_ROOT / "chroma_db"
CONFIG_PATH = CHROMA_PATH / "current_config.json"

BASE_URL = "http://172.28.18.101:8080"

OLLAMA_URL = "http://localhost:11434/api/generate"

MODEL = "mistral"