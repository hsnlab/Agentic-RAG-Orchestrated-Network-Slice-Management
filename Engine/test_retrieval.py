import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path="./vector_db"
)

collection = client.get_collection(
    "slice_snapshots"
)

query = """
URLLC slice.

Load ratio: 1.8

Operational state: overloaded.
"""

embedding = model.encode(query)

results = collection.query(
    query_embeddings=[embedding.tolist()],
    n_results=3
)
print(collection.count())
print(results["documents"][0])