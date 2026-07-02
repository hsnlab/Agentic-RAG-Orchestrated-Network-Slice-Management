from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from loader import load_documents
from tqdm import tqdm
from knowledge_profiles import choose_profile



##########################################################################
# Embedding model
##########################################################################

model = SentenceTransformer(
    "BAAI/bge-base-en-v1.5"
)


##########################################################################
# ChromaDB
##########################################################################

client = chromadb.PersistentClient(path="../chroma_db")

collection = client.get_or_create_collection(
    name="network_slice_knowledge"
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

profile = choose_profile()

documents = load_documents(
    categories=profile["categories"],
    include_files=profile.get("include_files")
)



##########################################################################
# Clear previous collection
##########################################################################

try:
    client.delete_collection("network_slice_knowledge")
except:
    pass

collection = client.create_collection(
    name="network_slice_knowledge"
)


##########################################################################
# Insert
##########################################################################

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
        metadata["slice_type"] = data["slice_type"]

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

