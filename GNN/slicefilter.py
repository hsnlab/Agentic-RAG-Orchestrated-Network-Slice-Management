import json
from pathlib import Path

folder = Path("GNN/outputs/jsonpredictions")

deleted = 0

for json_file in folder.glob("*.json"):
    try:
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        recommended_slice = (
            data.get("slice_classifier", {})
                .get("recommended_slice")
        )

        if recommended_slice == "Other":
            json_file.unlink()
            deleted += 1
            print(f"Törölve: {json_file.name}")

    except json.JSONDecodeError:
        print(f"Hibás JSON, kihagyva: {json_file.name}")
    except Exception as e:
        print(f"Hiba ({json_file.name}): {e}")

print(f"\nÖsszesen törölve: {deleted} fájl.")
