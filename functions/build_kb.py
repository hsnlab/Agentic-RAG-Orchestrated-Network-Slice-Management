"""
build_kb.py
===========
Non-interactive ChromaDB knowledge-base builder for the RAG container.

embedding.py is the original builder, but it calls embedding_models.choose_model(),
which uses input() and cannot run unattended in a container. This script does the
exact same work (same json_to_text serialization, same collection/config output
consumed by retriever.py) but always uses the FIRST model defined in
embedding_models.py (MODELS["1"] -> BAAI/bge-base-en-v1.5, collection "bge_base").

It is run once at container startup (see Docker/rag.entrypoint.sh) so the RAG
reads a ChromaDB written by the same chromadb version it queries with, instead
of a pre-built DB whose on-disk schema the installed chromadb bindings reject.
"""

from pathlib import Path
import json

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from loader import load_documents
from embedding_models import MODELS


# Mirror of embedding.py's json_to_text (inlined here because embedding.py runs
# interactive choose_model()/input() at import time and can't be imported in a
# container). Keep this in sync with embedding.py if the serialization changes.
def json_to_text(doc):
    category = doc["category"]
    data = doc["data"]

    if category == "api":
        text = f"""
Endpoint:
{data.get('endpoint', '')}

Method:
{data.get('method', '')}

Slice type:
{data.get('slice_type', '')}

Description:
{data.get('description', '')}

Fields:
"""
        for field in data.get("fields", []):
            text += f"""
- {field.get('name', '')}
Type: {field.get('type', '')}
Required: {field.get('required', False)}
"""
            if "unit" in field:
                text += f"Unit: {field.get('unit', '')}\n"
        return text

    elif category == "parameters":
        return f"""
Parameter:
{data.get('parameter', '')}

API Field:
{data.get('api_field', '')}

Description:
{data.get('description', '')}

Type:
{data.get('type', '')}

Unit:
{data.get('unit', '')}

Slice Types:
{", ".join(data.get('slice_types', []))}

Recommended:
{data.get('recommended', '')}

Keywords:
{", ".join(data.get('keywords', []))}
"""

    elif category == "standards":
        lines = [f"{key}: {value}" for key, value in data.items()]
        return "\n".join(lines)

    return json.dumps(data, ensure_ascii=False, indent=2)


BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"


def build():
    # Always the first model in embedding_models.py.
    model_info = MODELS["1"]
    print(f"[build_kb] using model: {model_info['name']} "
          f"(collection: {model_info['collection']})")

    model = SentenceTransformer(model_info["name"])

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Fresh collection every build so re-runs are idempotent.
    try:
        client.delete_collection(model_info["collection"])
        print(f"[build_kb] deleted existing collection: {model_info['collection']}")
    except Exception:
        print("[build_kb] no previous collection found.")

    collection = client.create_collection(name=model_info["collection"])

    documents = load_documents()
    print(f"[build_kb] loaded {len(documents)} documents.")

    for doc in tqdm(documents):
        text = json_to_text(doc)
        embedding = model.encode(text, normalize_embeddings=True).tolist()

        metadata = {"category": doc["category"]}
        data = doc["data"]
        if "slice_type" in data:
            metadata["slice_type"] = data["slice_type"]
        if "slice_types" in data:
            metadata["slice_types"] = ", ".join(data["slice_types"])
        if "parameter" in data:
            metadata["parameter"] = data["parameter"]
        if "concept" in data:
            metadata["concept"] = data["concept"]

        collection.add(
            ids=[doc["id"]],
            documents=[text],
            embeddings=[embedding],
            metadatas=[metadata],
        )

    config = {
        "model": model_info["name"],
        "collection": model_info["collection"],
    }
    config_path = CHROMA_DIR / "current_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("=" * 60)
    print("[build_kb] Knowledge Base created.")
    print(f"[build_kb] ChromaDB path: {CHROMA_DIR}")
    print(f"[build_kb] Collection: {collection.name}")
    print(f"[build_kb] Documents: {collection.count()}")
    print(f"[build_kb] Config saved to: {config_path}")
    print("=" * 60)


if __name__ == "__main__":
    build()
