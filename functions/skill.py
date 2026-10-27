from pathlib import Path
from llm_test import generate_slice
from slice_api import SliceAPI
import json
import time

api = SliceAPI()


def create_network_slice(
    user_query,
    use_rag=True,
    benchmark=False
):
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

    # Benchmark esetén külön mappába mentjük az eredményeket.
    if benchmark:
        mode = "rag" if use_rag else "no_rag"
        output_dir = root_dir / "benchmark_results" / mode
        output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    json_files = sorted(predictions_dir.glob("*.json"))

    print(f"Found {len(json_files)} prediction files.")
    print(f"RAG enabled: {use_rag}")
    print(f"Benchmark mode: {benchmark}")

    for json_file in json_files:
        print("\n" + "=" * 60)
        print(f"Processing: {json_file.name}")
        print("=" * 60)

        with open(json_file, "r", encoding="utf-8") as f:
            traffic_prediction = json.load(f)

        start_time = time.perf_counter()

        # Konfigurációgenerálás RAG-gal vagy anélkül.
        request_json = generate_slice(
            user_query=user_query,
            traffic_data=traffic_prediction,
            use_rag=use_rag
        )

        generation_time = time.perf_counter() - start_time

        # Benchmark esetén csak generálunk és mentünk.
        # Nem hívjuk meg az API-t, és nem töröljük a bemenetet.
        if benchmark:
            result = {
                "prediction_file": json_file.name,
                "use_rag": use_rag,
                "generation_time_seconds": generation_time,
                "request": request_json
            }

            output_file = output_dir / (
                json_file.stem + "_result.json"
            )

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(
                    result,
                    f,
                    indent=4,
                    ensure_ascii=False
                )

            print(f"Result saved to: {output_file}")
            print(f"Generation time: {generation_time:.2f} seconds")

        else:
            # Normál működés: API-hívás és az eredmény eltárolása.
            api_result = api.create_slice(request_json)

            result = {
                "prediction_file": json_file.name,
                "request": request_json,
                "result": api_result
            }

            # A normál működés megőrzi az eredeti fájltörlési logikát.
            json_file.unlink()
            print(f"Deleted: {json_file.name}")

        results.append(result)

    return results
