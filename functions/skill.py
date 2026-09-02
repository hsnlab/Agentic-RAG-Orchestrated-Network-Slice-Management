from pathlib import Path
from llm_test import generate_attach_request
from slice_api import SliceAPI
import json


api = SliceAPI()


SLICE_CONFIG = {
    "URLLC": {
        "sliceId": "slice1",
        "imsi": "202031001004153"
    },
    "eMBB": {
        "sliceId": "slice2",
        "imsi": "202031001004123"
    }
}


def create_network_slice(user_query):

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

        # =====================================================
        # Slice classifier eredménye
        # =====================================================

        try:

            recommended_slice = (
                traffic_prediction[
                    "slice_classifier"
                ][
                    "recommended_slice"
                ]
            )

        except KeyError:

            raise ValueError(
                f"Missing slice_classifier.recommended_slice "
                f"in {json_file.name}"
            )

        # =====================================================
        # Slice + IMSI kiválasztása
        # =====================================================

        if recommended_slice not in SLICE_CONFIG:

            raise ValueError(
                f"Unknown recommended slice: "
                f"{recommended_slice}"
            )

        slice_config = SLICE_CONFIG[recommended_slice]

        slice_id = slice_config["sliceId"]
        imsi = slice_config["imsi"]

        print("\n========== SLICE SELECTION ==========")
        print(f"Recommended slice: {recommended_slice}")
        print(f"sliceId: {slice_id}")
        print(f"IMSI: {imsi}")
        print("=====================================")

        # =====================================================
        # LLM → csak a data rate értékeket határozza meg
        # =====================================================

        request_json = generate_attach_request(
            user_query=user_query,
            traffic_data=traffic_prediction,
            imsi=imsi,
            slice_id=slice_id
        )

        # =====================================================
        # API
        # =====================================================

        result = api.create_slice(request_json)

        results.append({
            "prediction_file": json_file.name,
            "recommended_slice": recommended_slice,
            "request": request_json,
            "result": result
        })

        json_file.unlink()

        print(f"Deleted: {json_file.name}")

    return results
