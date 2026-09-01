from pathlib import Path
from llm_test import generate_attach_request
from slice_api import SliceAPI
import json

api = SliceAPI()


def create_network_slice(user_query, imsi, slice_id):

    root_dir = Path(__file__).resolve().parent.parent

    predictions_dir = (
        root_dir
        / "GNN"
        / "outputs"
        / "jsonpredictions"
    )

    if not predictions_dir.exists():
        raise FileNotFoundError(
            f"A(z) {predictions_dir} mappa nem található!"
        )

    results = []

    json_files = sorted(predictions_dir.glob("*.json"))

    print(f"Found {len(json_files)} prediction files.")

    for json_file in json_files:

        print("\n" + "=" * 60)
        print(f"Processing: {json_file.name}")
        print("=" * 60)

        with open(json_file, "r", encoding="utf-8") as f:
            traffic_prediction = json.load(f)

        request_json = generate_attach_request(
            user_query=user_query,
            traffic_data=traffic_prediction,
            imsi=imsi,
            slice_id=slice_id
        )

        result = api.create_slice(request_json)

        results.append({
            "prediction_file": json_file.name,
            "request": request_json,
            "result": result
        })

        json_file.unlink()

        print(f"Deleted: {json_file.name}")

    return results
