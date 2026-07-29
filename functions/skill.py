from pathlib import Path
from llm_test import generate_slice
from slice_api import SliceAPI
import json

api = SliceAPI()

def create_network_slice(user_query, json_file_path: str = None):
    
    if json_file_path is None:
        
        root_dir = Path(__file__).resolve().parent.parent
        path = root_dir / "GNN" / "outputs" / "predictions.json"
    else:
        path = Path(json_file_path)

    if not path.exists():
        raise FileNotFoundError(f"A(z) {path} fájl nem található!")
        
    with open(path, "r", encoding="utf-8") as f:
        traffic_predictions = json.load(f)

    request_json = generate_slice(user_query, traffic_predictions)

    result = api.create_slice(request_json)

    return result