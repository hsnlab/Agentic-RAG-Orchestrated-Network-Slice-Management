from logging import config
from unicodedata import category

import chromadb
from sentence_transformers import SentenceTransformer
from embedding_models import choose_model
from knowledge_profiles import choose_profile
import json
from config import CHROMA_PATH, CONFIG_PATH


class KnowledgeRetriever:

    def __init__(self):

        with open(CONFIG_PATH) as f:
            config = json.load(f)

        self.model = SentenceTransformer(config["model"])

        self.client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = self.client.get_collection(
            name=config["collection"]
        )
        self.categories = None
        print("Collection:", self.collection.name)
        print("Document count:", self.collection.count())
    ############################################################

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
        categories: list | None = None
    ):

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k
        }

        if category is not None:

            kwargs["where"] = {
                "category": category
            }

        elif categories is not None:

            kwargs["where"] = {
                "category": {
                    "$in": categories
                }
            }
        print(self.categories)
        results = self.collection.query(**kwargs)
        print("Found:", len(results["ids"][0]))

        documents = []

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for idx, doc, meta, dist in zip(
            ids,
            docs,
            metas,
            distances
        ):

            documents.append(
                {
                    "id": idx,
                    "document": doc,
                    "metadata": meta,
                    "distance": dist
                }
            )

        return documents

    def retrieve_slice_docs(self, query: str):

        query_lower = query.lower()

        if "urllc" in query_lower:
            slice_type = "urllc"
        else:
            slice_type = "embb"

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        ).tolist()

        results = self.collection.query(
            query_embeddings=[query_embedding],
            where={"slice": slice_type}, 
            n_results=100
        )

        documents = []

        ids = results["ids"][0]
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]

        for idx, doc, meta, dist in zip(ids, docs, metas, distances):

            documents.append({
                "id": idx,
                "document": doc,
                "metadata": meta,
                "distance": dist
            })

        print(f"Using {len(documents)} {slice_type.upper()} documents.")

        return documents

    ############################################################

    def retrieve_api(self, query, top_k=2):

        return self.retrieve(
            query=query,
            top_k=top_k,
            category="api"
        )

    ############################################################

    def retrieve_parameters(self, query, top_k=5):

        return self.retrieve(
            query=query,
            top_k=top_k,
            category="parameters"
        )

    ############################################################

    def retrieve_standards(self, query, top_k=5):

        return self.retrieve(
            query=query,
            top_k=top_k,
            category="standards"
        )

    def retrieve_tdk(self, query, top_k=8):
        return self.retrieve(
            query=query,
            top_k=top_k,
            category="TDK"
        )
    def _format_documents(self, results):
        documents = []

        for idx, doc, meta in zip(
            results["ids"],
            results["documents"],
            results["metadatas"]
        ):
            documents.append({
                "id": idx,
                "document": doc,
                "metadata": meta
            })

        return documents


    def retrieve_all_parameters(self):
        results = self.collection.get(
            where={"category": "parameters"},
            include=["documents", "metadatas"]
        )

        documents = self._format_documents(results)
        print(f"Parameter documents: {len(documents)}")
        return documents
    def retrieve_api_schemas(self):
        results = self.collection.get(
            where={"category": "api"},
            include=["documents", "metadatas"]
        )

        documents = self._format_documents(results)
        print(f"API schema documents: {len(documents)}")
        return documents



    def retrieve_profiles(self, slice_type: str):
        slice_type = slice_type.strip().lower()

        prefix_map = {
            "embb": "embb_",
            "urllc": "urllc_",
        }

        if slice_type not in prefix_map:
            raise ValueError(
                f"Invalid slice_type: {slice_type}. "
                "Expected 'eMBB' or 'URLLC'."
            )

        required_prefix = prefix_map[slice_type]

        results = self.collection.get(
            include=["documents", "metadatas"]
        )

        documents = []

        ids = results.get("ids") or []
        contents = results.get("documents") or []
        metadatas = results.get("metadatas") or []

        for idx, doc, meta in zip(ids, contents, metadatas):
            doc_id_lower = idx.lower()

            # Kizárólag a kért szelettípus profiljai kerülnek be.
            if not doc_id_lower.startswith(required_prefix):
                continue

            documents.append({
                "id": idx,
                "document": doc or "",
                "metadata": meta or {}
            })

        print(
            f"{slice_type.upper()} profile documents: "
            f"{len(documents)}"
        )

        for item in documents:
            print(f"- {item['id']}")

        return documents



##########################################################################

if __name__ == "__main__":

    retriever = KnowledgeRetriever()
    categories = choose_profile()

    query = "Create an eMBB slice for streaming."

    print("=" * 80)
    print(query)
    print("=" * 80)

    docs = retriever.retrieve_tdk(query)

    for d in docs:

        print("\n")
        print("-" * 80)

        print("ID:")
        print(d["id"])

        print("\nCategory:")
        print(d["metadata"]["category"])

        print("\nDistance:")
        print(d["distance"])

        print("\nDocument:")
        print(d["document"][:400])

    