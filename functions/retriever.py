from pathlib import Path
import json

import chromadb
from sentence_transformers import SentenceTransformer


# ============================================================
# Project paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "chroma_db"


class KnowledgeRetriever:

    def __init__(self):

        # ----------------------------------------------------
        # Load ChromaDB configuration
        # ----------------------------------------------------

        config_path = (
            CHROMA_DIR / "current_config.json"
        )

        if not config_path.exists():

            raise FileNotFoundError(
                f"ChromaDB configuration not found: "
                f"{config_path}"
            )

        with open(
            config_path,
            "r",
            encoding="utf-8"
        ) as f:

            config = json.load(f)


        # ----------------------------------------------------
        # Load embedding model
        # ----------------------------------------------------

        self.model = SentenceTransformer(
            config["model"]
        )


        # ----------------------------------------------------
        # Connect to ChromaDB
        # ----------------------------------------------------

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_DIR)
        )


        # ----------------------------------------------------
        # Load collection
        # ----------------------------------------------------

        self.collection = self.client.get_collection(
            name=config["collection"]
        )


        print(
            "ChromaDB path:",
            CHROMA_DIR
        )

        print(
            "Collection:",
            self.collection.name
        )

        print(
            "Document count:",
            self.collection.count()
        )


    def retrieve(
        self,
        query: str,
        top_k: int = 10
    ):

        # ----------------------------------------------------
        # Create query embedding
        # ----------------------------------------------------

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()


        # ----------------------------------------------------
        # Query ChromaDB
        # ----------------------------------------------------

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )


        # ----------------------------------------------------
        # Format results
        # ----------------------------------------------------

        documents = []

        for idx, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            documents.append(
                {
                    "id": idx,
                    "document": doc,
                    "metadata": meta,
                    "distance": dist
                }
            )


        print(
            "Found:",
            len(documents)
        )


        return documents


# ============================================================
# Optional direct test
# ============================================================

if __name__ == "__main__":

    retriever = KnowledgeRetriever()

    results = retriever.retrieve(
        query="used data rate for UE attach request",
        top_k=10
    )

    print("\nRetrieved documents:")

    for doc in results:

        print(
            f"- {doc['id']}"
        )
