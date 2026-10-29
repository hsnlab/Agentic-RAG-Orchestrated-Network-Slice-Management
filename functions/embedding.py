from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from loader import load_documents
from tqdm import tqdm
from embedding_models import choose_model
import json
from config import CHROMA_PATH, CONFIG_PATH


##########################################################################
# Embedding model
##########################################################################
model_info = choose_model()




model = SentenceTransformer(model_info["name"])


##########################################################################
# ChromaDB
##########################################################################

client = chromadb.PersistentClient(path=CHROMA_PATH)

collection = client.get_or_create_collection(
    name=model_info["collection"]
)


##########################################################################
# JSON -> Text
##########################################################################

def json_to_text(doc):

    category = doc["category"]
    data = doc["data"]

    if category == "api":

        text = f"""
Endpoint:
{data['endpoint']}

Method:
{data['method']}

Slice type:
{data['slice_type']}

Description:
{data['description']}

Fields:
"""

        for field in data["fields"]:

            text += f"""
- {field['name']}
Type: {field.get('type','')}
Required: {field.get('required',False)}
"""

            if "unit" in field:
                text += f"Unit: {field['unit']}\n"

        return text

    ########################################################

    elif category == "parameters":

        text = f"""
Parameter:
{data['parameter']}

API Field:
{data.get('api_field','')}

Description:
{data['description']}

Type:
{data.get('type','')}

Unit:
{data.get('unit','')}

Slice Types:
{", ".join(data.get("slice_types",[]))}

Recommended:
{data.get("recommended","")}

Keywords:
{", ".join(data.get("keywords",[]))}
"""

        return text

    ########################################################

    elif category == "standards":

        lines = []

        for key, value in data.items():

            lines.append(f"{key}: {value}")

        return "\n".join(lines)

    ########################################################

    return str(data)


##########################################################################
# Load docs
##########################################################################

documents = load_documents()



##########################################################################
# Clear previous collection
##########################################################################

try:
    client.delete_collection(model_info["collection"])
except:
    pass

collection = client.create_collection(
    name=model_info["collection"]
)


##########################################################################
# Insert
##########################################################################

for doc in tqdm(documents):
    try:
        text = json_to_text(doc)
    except (KeyError, TypeError) as e:
        print("\n\nHibás JSON-dokumentum!")
        print("Dokumentum ID:", doc.get("id"))
        print("Kategória:", doc.get("category"))
        print("Hiányzó vagy hibás mező:", repr(e))
        print("Dokumentum tartalma:")
        print(json.dumps(doc, indent=4, ensure_ascii=False))
        raise

    embedding = model.encode(
        text,
        normalize_embeddings=True
    ).tolist()

    metadata = {
        "category": doc["category"]
    }

    data = doc["data"]

    if "slice_type" in data:
        metadata["slice_type"] = data["slice_type"]

    if "slice_types" in data:
        metadata["slice_types"] = data["slice_types"]

    if "parameter" in data:
        metadata["parameter"] = data["parameter"]

    if "concept" in data:
        metadata["concept"] = data["concept"]

    collection.add(
        ids=[doc["id"]],
        documents=[text],
        embeddings=[embedding],
        metadatas=[metadata]
    )


print()

print("=" * 60)
print("Knowledge Base created successfully.")
print(f"Documents: {collection.count()}")
print("=" * 60)
config = {
    "model": model_info["name"],
    "collection": model_info["collection"]
}

with open(CONFIG_PATH, "w") as f:
    json.dump(config, f, indent=4)

print("Current configuration saved.")
print("Collection:", collection.name)
print("Documents:", collection.count())
