
from pathlib import Path
import json
from statistics import mean

from llm_test import generate_attach_request
from slice_api import SliceAPI


api = SliceAPI()


SLICE_CONFIG = {
    "URLLC": {
        "sliceId": "slice1",
        "imsi": "202031001004123"
    },
    "eMBB": {
        "sliceId": "slice2",
        "imsi": "202031001004122"
    }
}


# Ezek a jellemzők a teljes forgalmi mennyiséget írják le.
SUM_FIELDS = {
    "total_fwd_bytes",
    "total_bwd_bytes"
}

# Ezekből átlagot számolunk.
MEAN_FIELDS = {
    "latency_proxy",
    "jitter_proxy",
    "packet_length_mean",
    "packet_length_std",
    "packet_length_variance"
}


def aggregate_predictions(items, slice_name):
    """
    Több, azonos slice-hoz tartozó JSON-predikció
    egyetlen aggregált predikcióvá alakítása.
    """

    if not items:
        raise ValueError(
            f"Nincs aggregálható adat ehhez: {slice_name}"
        )

    predictions = [
        item["data"]["prediction"]
        for item in items
    ]

    aggregated_prediction = {}

    # A teljes forgalmi mennyiségek összeadása.
    for field in SUM_FIELDS:
        values = [
            float(p[field])
            for p in predictions
            if field in p and p[field] is not None
        ]

        if values:
            aggregated_prediction[field] = sum(values)

    # A többi forgalmi jellemző átlaga.
    for field in MEAN_FIELDS:
        values = [
            float(p[field])
            for p in predictions
            if field in p and p[field] is not None
        ]

        if values:
            aggregated_prediction[field] = mean(values)

    # Az eredeti sémához tartozó metaadatok.
    first_data = items[0]["data"]

    aggregated = {
        "horizon_seconds": first_data.get(
            "horizon_seconds"
        ),
        "window_size": first_data.get(
            "window_size"
        ),
        "targets": first_data.get("targets", {}),
        "prediction": aggregated_prediction,
        "slice_classifier": {
            "recommended_slice": slice_name,
            "classification_type": "aggregated",
            "source_flow_count": len(items),
            "aggregation_method": {
                "total_fwd_bytes": "sum",
                "total_bwd_bytes": "sum",
                "latency_proxy": "mean",
                "jitter_proxy": "mean",
                "packet_length_mean": "mean",
                "packet_length_std": "mean",
                "packet_length_variance": "mean"
            }
        }
    }

    return aggregated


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
            f"A mappa nem található: {predictions_dir}"
        )

    json_files = sorted(predictions_dir.glob("*.json"))

    print(f"Found {len(json_files)} prediction files.")

    # A két slice-hoz tartozó predikciók gyűjtése.
    grouped = {
        "URLLC": [],
        "eMBB": []
    }

    # Az összes fájl beolvasása, LLM-hívás nélkül.
    for json_file in json_files:

        with open(json_file, "r", encoding="utf-8") as f:
            traffic_prediction = json.load(f)

        try:
            recommended_slice = (
                traffic_prediction[
                    "slice_classifier"
                ][
                    "recommended_slice"
                ]
            )
        except KeyError as exc:
            raise ValueError(
                f"Hiányzó slice_classifier.recommended_slice: "
                f"{json_file.name}"
            ) from exc

        if recommended_slice not in SLICE_CONFIG:
            raise ValueError(
                f"Ismeretlen slice: {recommended_slice} "
                f"({json_file.name})"
            )

        grouped[recommended_slice].append({
            "file": json_file,
            "data": traffic_prediction
        })

    print("\n========== AGGREGATION SUMMARY ==========")

    for slice_name, items in grouped.items():
        print(f"{slice_name}: {len(items)} JSON")

    print("=========================================")

    results = []

    # Csak két csoporton iterálunk, nem az összes JSON-on.
    for slice_name, items in grouped.items():

        if not items:
            print(
                f"\nSkipping {slice_name}: no matching JSON files."
            )
            continue

        print(f"\n{'=' * 60}")
        print(f"Processing aggregated slice: {slice_name}")
        print(f"Number of source files: {len(items)}")
        print(f"{'=' * 60}")

        # 1. Aggregált forgalmi predikció.
        aggregated_data = aggregate_predictions(
            items,
            slice_name
        )

        # 2. Az IMSI és sliceId változatlanul, Pythonból jön.
        slice_config = SLICE_CONFIG[slice_name]

        slice_id = slice_config["sliceId"]
        imsi = slice_config["imsi"]

        # 3. Egyetlen LLM-hívás az adott slice-hoz.
        request_json = generate_attach_request(
            user_query=user_query,
            traffic_data=aggregated_data,
            imsi=imsi,
            slice_id=slice_id
        )

        # 4. Egyetlen API-hívás az adott slice-hoz.
        result = api.create_slice(request_json)

        results.append({
            "recommended_slice": slice_name,
            "source_files": [
                item["file"].name for item in items
            ],
            "source_flow_count": len(items),
            "aggregated_prediction": aggregated_data,
            "request": request_json,
            "result": result
        })

    # Csak a sikeres feldolgozás után töröljük a forrásfájlokat.
    # Ha bármelyik LLM- vagy API-hívás hibát dob, ez a rész
    # nem fut le, így a fájlok megmaradnak.
    for json_file in json_files:
        json_file.unlink()
        print(f"Deleted: {json_file.name}")

    return results
