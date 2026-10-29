
import json
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer

from config import CHROMA_PATH, CONFIG_PATH


class KnowledgeRetriever:

    def __init__(self):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        self.model = SentenceTransformer(config["model"])

        self.client = chromadb.PersistentClient(
            path=CHROMA_PATH
        )

        self.collection = self.client.get_collection(
            name=config["collection"]
        )

        print("Collection:", self.collection.name)
        print("Document count:", self.collection.count())

    @staticmethod
    def _normalize_slice_type(slice_type: str) -> str:
        value = slice_type.strip().lower()

        if value not in {"embb", "urllc"}:
            raise ValueError(
                f"Unknown slice type: {slice_type}"
            )

        return value

    def _get_all_documents(self):
        """Lekéri a dokumentumokat és a már eltárolt embeddingeket."""
        results = self.collection.get(
            include=["documents", "metadatas", "embeddings"]
        )

        ids = results.get("ids") or []
        contents = results.get("documents") or []
        metadatas = results.get("metadatas") or []
        embeddings = results.get("embeddings")

        if embeddings is None:
            raise RuntimeError(
                "A ChromaDB nem adott vissza embeddingeket. "
                "Ellenőrizd a collection állapotát."
            )

        documents = []

        for doc_id, content, metadata, embedding in zip(
            ids, contents, metadatas, embeddings
        ):
            documents.append({
                "id": doc_id,
                "document": content or "",
                "metadata": metadata or {},
                "embedding": np.asarray(
                    embedding, dtype=np.float32
                )
            })

        return documents

    @staticmethod
    def _is_relevant_to_slice(doc, slice_type):
        """Eldönti, hogy egy dokumentum használható-e az adott slice-hoz."""
        metadata = doc["metadata"]
        category = str(
            metadata.get("category", "")
        ).strip().lower()

        doc_id = doc["id"].lower()
        slice_types = metadata.get("slice_types") or []
        slice_types = {
            str(value).strip().lower()
            for value in slice_types
        }

        # Az általános API-sémák mindkét típushoz használhatók.
        if category == "api":
            return True

        # Általános paraméterdokumentumok.
        if category == "parameters":
            if not slice_types:
                # Ha a dokumentum nem jelöl szelettípust,
                # csak általános paraméterként használjuk.
                return True

            return slice_type in slice_types

        # Szelettípus-specifikus paraméterkategóriák.
        if category in {"embb_parameters", "urllc_parameters"}:
            return category == f"{slice_type}_parameters"

        # Profilok kiválasztása az azonosító előtagja alapján.
        if doc_id.startswith(f"{slice_type}_"):
            return True

        # Az egyéb dokumentumok nem kerülnek automatikusan
        # a szelettípushoz tartozó jelöltek közé.
        return False

    def retrieve_for_slice(
        self,
        query: str,
        slice_type: str,
        top_k: int | None = None
    ):
        """
        Kötelező API- és paraméterdokumentumok,
        valamint top-k szemantikus találat.
        """
        slice_type = self._normalize_slice_type(slice_type)

        if top_k is None:
            top_k = 13 if slice_type == "embb" else 9

        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        all_documents = self._get_all_documents()

        candidates = [
            doc for doc in all_documents
            if self._is_relevant_to_slice(doc, slice_type)
        ]

        if not candidates:
            raise RuntimeError(
                f"No documents available for {slice_type.upper()}."
            )

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        )

        # A dokumentumok embeddingjei is normalizáltak.
        # Normalizált vektoroknál a skalárszorzat koszinuszhasonlóság.
        for doc in candidates:
            doc["similarity"] = float(
                np.dot(query_embedding, doc["embedding"])
            )

        # A kötelező dokumentumokat megőrizzük.
        mandatory = []
        optional = []

        for doc in candidates:
            metadata = doc["metadata"]
            category = str(
                metadata.get("category", "")
            ).strip().lower()

            doc_id = doc["id"].lower()

            is_api_schema = category == "api"

            is_parameter_doc = (
                category in {
                    "parameters",
                    f"{slice_type}_parameters"
                }
            )

            if is_api_schema or is_parameter_doc:
                mandatory.append(doc)
            else:
                optional.append(doc)

        # A további találatokat hasonlóság szerint rangsoroljuk.
        optional.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        # A top_k az opcionális szemantikus találatok száma.
        selected = mandatory + optional[:top_k]

        # Az embeddinget nem adjuk tovább a promptépítőnek.
        output = []

        for doc in selected:
            output.append({
                "id": doc["id"],
                "document": doc["document"],
                "metadata": doc["metadata"],
                "similarity": doc["similarity"]
            })

        print(
            f"{slice_type.upper()}: "
            f"{len(mandatory)} mandatory documents, "
            f"{min(top_k, len(optional))} semantic results, "
            f"{len(output)} total documents."
        )

        for doc in output:
            print(
                f"- {doc['id']} "
                f"(category={doc['metadata'].get('category')}, "
                f"similarity={doc['similarity']:.4f})"
            )

        return output
