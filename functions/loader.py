from pathlib import Path
import json


KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def load_documents():

    documents = []

    for folder in ["api", "parameters", "standards"]:

        folder_path = KNOWLEDGE_DIR / folder

        if not folder_path.exists():
            continue

        for file in folder_path.glob("*.json"):

            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            documents.append(
                {
                    "id": file.stem,
                    "filename": file.name,
                    "category": folder,
                    "data": data,
                }
            )

    return documents


if __name__ == "__main__":

    docs = load_documents()

    print(f"Loaded {len(docs)} documents.\n")

    for doc in docs:
        print(
            f"[{doc['category']}] {doc['filename']} -> {doc['id']}"
        )