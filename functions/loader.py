from pathlib import Path
import json
import os

print(os.path.exists("../chroma_db/current_config.json"))

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"

AVAILABLE_CATEGORIES = [
    "eMBB profiles",
    "URLLC profiles",
    "parameters",
    "eMBB_parameters",
    "URLLC_parameters"
]


def load_documents(categories=None, include_files=None):

    # Ha nincs megadva kategória, akkor mindent betölt
    if categories is None:
        categories = AVAILABLE_CATEGORIES

    # Ha csak bizonyos fájlokat szeretnénk
    if include_files is not None:
        include_files = set(include_files)

    documents = []

    for folder in categories:

        folder_path = KNOWLEDGE_DIR / folder

        if not folder_path.exists():
            continue

        for file in folder_path.glob("*.json"):

            # Ha fájlszűrés van, csak azokat töltse be
            if include_files is not None and file.stem not in include_files:
                continue

            with open(file, "r", encoding="utf-8") as f:
                raw_data = json.load(f)

            # --- BIZTONSÁGI JAVÍTÁS ---
            # Ha a JSON-fájl belső tartalma is tartalmaz egy "data" kulcsot, 
            # akkor kibontjuk, hogy elkerüljük a duplázódást (pl. api fájloknál).
            if isinstance(raw_data, dict) and "data" in raw_data and isinstance(raw_data["data"], dict):
                data = raw_data["data"]
            else:
                data = raw_data
            # ---------------------------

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
        print(f"[{doc['category']}] {doc['filename']}")

print(os.path.exists("../chroma_db/current_config.json"))