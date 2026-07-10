from pathlib import Path
import json
import requests

from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder

INPUT_DIR = Path("test/input")
EXPECTED_DIR = Path("test/expected")
OUTPUT_DIR = Path("test/generated")

OUTPUT_DIR.mkdir(exist_ok=True)

retriever = KnowledgeRetriever()
builder = PromptBuilder()

for input_file in sorted(INPUT_DIR.glob("*.txt")):

    query = input_file.read_text(encoding="utf-8")

    docs = retriever.retrieve(query, top_k=8)

    prompt = builder.build(query, docs)

    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 8192
            }
        }
    )

    response = r.json()["response"]

    output_file = OUTPUT_DIR / input_file.with_suffix(".json").name
    output_file.write_text(response, encoding="utf-8")