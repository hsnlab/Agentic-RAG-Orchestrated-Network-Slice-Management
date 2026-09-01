import json

import chromadb
from sentence_transformers import SentenceTransformer


class KnowledgeRetriever:

    def __init__(self):

        with open("../chroma_db/current_config.json", "r") as f:
            config = json.load(f)

        self.model = SentenceTransformer(config["model"])

        self.client = chromadb.PersistentClient(
            path="../chroma_db"
        )

        self.collection = self.client.get_collection(
            name=config["collection"]
        )

        print("Collection:", self.collection.name)
        print("Document count:", self.collection.count())

    def retrieve(self, query: str, top_k: int = 10):

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        documents = []

        for idx, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            documents.append({
                "id": idx,
                "document": doc,
                "metadata": meta,
                "distance": dist
            })

        print("Found:", len(documents))

        return documents
