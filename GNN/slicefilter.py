import json
from pathlib import Path

folder = Path("GNN/outputs/jsonpredictions")

deleted = 0

for json_file in folder.glob("*.json"):
    try:
        with json_file.open("r", encoding="utf-8") as f:
            data = json.load(f)

        # 1. Other network slice
        recommended_slice = (
            data.get("slice_classifier", {})
                .get("recommended_slice")
        )

        if recommended_slice == "Other":
            json_file.unlink()
            deleted += 1
            print(f"Törölve (Other): {json_file.name}")
            continue

        # 2. Van-e 0 érték valamelyik predictionben?
        prediction = data.get("prediction", {})

        has_zero_prediction = any(
            isinstance(value, (int, float)) and value == 0
            for value in prediction.values()
        )

        if has_zero_prediction:
            json_file.unlink()
            deleted += 1
            print(f"Törölve (0 prediction): {json_file.name}")

    except json.JSONDecodeError:
        print(f"Hibás JSON, kihagyva: {json_file.name}")

    except Exception as e:
        print(f"Hiba ({json_file.name}): {e}")

print(f"\nÖsszesen törölve: {deleted} fájl.")