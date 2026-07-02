from pathlib import Path
import json


KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"

AVAILABLE_CATEGORIES = [
    "api",
    "parameters",
    "standards",
]


def load_documents(categories=None, include_files=None):

    if categories is None:
        categories = AVAILABLE_CATEGORIES

    if include_files is not None:
        include_files = set(include_files)

    documents = []

    for folder in categories:

        folder_path = KNOWLEDGE_DIR / folder

        if not folder_path.exists():
            continue

        for file in folder_path.glob("*.json"):

            if include_files is not None and file.stem not in include_files:
                continue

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

    docs = load_documents(
        categories=["api", "parameters"]
    )

    print(f"Loaded {len(docs)} documents.\n")

    for doc in docs:
        print(f"[{doc['category']}] {doc['filename']}")