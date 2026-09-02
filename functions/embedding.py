from pathlib import Path
import json

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from loader import load_documents
from embedding_models import choose_model


# ============================================================
# Project paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"


# ============================================================
# Embedding model
# ============================================================

model_info = choose_model()

model = SentenceTransformer(
    model_info["name"]
)


# ============================================================
# ChromaDB
# ============================================================

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


# ============================================================
# JSON -> Text
# ============================================================

def json_to_text(doc):

    category = doc["category"]
    data = doc["data"]

    # --------------------------------------------------------
    # API
    # --------------------------------------------------------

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

                text += (
                    f"Unit: {field.get('unit', '')}\n"
                )

        return text

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    elif category == "parameters":

        text = f"""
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

        return text

    # --------------------------------------------------------
    # Standards / other structured documents
    # --------------------------------------------------------

    elif category == "standards":

        lines = []

        for key, value in data.items():

            lines.append(
                f"{key}: {value}"
            )

        return "\n".join(lines)

    # --------------------------------------------------------
    # Everything else
    # --------------------------------------------------------

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2
    )


# ============================================================
# Load documents
# ============================================================

documents = load_documents()

print(
    f"Loaded {len(documents)} documents."
)


# ============================================================
# Remove old collection
# ============================================================

try:

    client.delete_collection(
        model_info["collection"]
    )

    print(
        f"Deleted old collection: "
        f"{model_info['collection']}"
    )

except Exception:

    print("No previous collection found.")


# ============================================================
# Create new collection
# ============================================================

collection = client.create_collection(
    name=model_info["collection"]
)


# ============================================================
# Insert documents
# ============================================================

for doc in tqdm(documents):

    text = json_to_text(doc)

    embedding = model.encode(
        text,
        normalize_embeddings=True
    ).tolist()

    metadata = {
        "category": doc["category"]
    }

    data = doc["data"]

    if "slice_type" in data:

        metadata["slice_type"] = (
            data["slice_type"]
        )

    if "slice_types" in data:

        metadata["slice_types"] = (
            ", ".join(data["slice_types"])
        )

    if "parameter" in data:

        metadata["parameter"] = (
            data["parameter"]
        )

    if "concept" in data:

        metadata["concept"] = (
            data["concept"]
        )

    collection.add(
        ids=[doc["id"]],
        documents=[text],
        embeddings=[embedding],
        metadatas=[metadata]
    )


# ============================================================
# Save configuration
# ============================================================

config = {
    "model": model_info["name"],
    "collection": model_info["collection"]
}

CHROMA_DIR.mkdir(
    parents=True,
    exist_ok=True
)

config_path = CHROMA_DIR / "current_config.json"

with open(
    config_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=4
    )


# ============================================================
# Result
# ============================================================

print()
print("=" * 60)
print("Knowledge Base created successfully.")
print(
    f"ChromaDB path: {CHROMA_DIR}"
)
print(
    f"Collection: {collection.name}"
)
print(
    f"Documents: {collection.count()}"
)
print("=" * 60)

print(
    f"Current configuration saved to: "
    f"{config_path}"
)