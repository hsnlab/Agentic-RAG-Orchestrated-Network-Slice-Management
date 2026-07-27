from pathlib import Path
from llm_test import generate_slice
from slice_api import SliceAPI
import json
import requests

api = SliceAPI()


def create_network_slice(user_query,json_file_path: str = "predictions.json"):
    url = "https://raw.githubusercontent.com/hsnlab/Agentic-RAG-Orchestrated-Network-Slice-Management/GNN/GNN/outputs/predictions.json"
    print("Predikciók lekérése a GNN ágról...")
    response = requests.get(url)
    
    if response.status_code != 200:
        raise RuntimeError(f"Nem sikerült letölteni a predikciót a GNN ágról. Státusz: {response.status_code}")
    

    traffic_predictions = response.json()
    request_json = generate_slice(user_query,traffic_predictions)

    result = api.create_slice(request_json)

    return result