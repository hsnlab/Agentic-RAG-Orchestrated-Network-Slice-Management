import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("bge_base")

print("Rekordok száma:", collection.count())

data = collection.get(include=["metadatas"])

for doc_id, metadata in zip(data["ids"], data["metadatas"]):
    print(doc_id, metadata)