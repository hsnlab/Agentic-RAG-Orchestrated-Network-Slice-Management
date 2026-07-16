from pathlib import Path
import json
import requests


from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder
from pydantic import ValidationError
from models import EmbbRequest, UrllcRequest

INPUT_DIR = Path("test/input")
EXPECTED_DIR = Path("test/expected")
OUTPUT_DIR = Path("test/generated")

OUTPUT_DIR.mkdir(exist_ok=True)

retriever = KnowledgeRetriever()
builder = PromptBuilder()

MAX_ATTEMPTS = 50

for input_file in sorted(INPUT_DIR.glob("*.txt")):

    query = input_file.read_text(encoding="utf-8")

    docs = retriever.retrieve(query, top_k=8)

    prompt = builder.build(query, docs)

    valid = False

    for attempt in range(1, MAX_ATTEMPTS + 1):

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

        try:
            data = json.loads(response)

            if data["endpoint"].endswith("/embb"):
                EmbbRequest.model_validate(data)

            elif data["endpoint"].endswith("/urllc"):
                UrllcRequest.model_validate(data)

            print(f"[OK] {input_file.name} (attempt {attempt})")

            output_file = OUTPUT_DIR / input_file.with_suffix(".json").name
            output_file.write_text(response, encoding="utf-8")

            valid = True
            break

        except (ValidationError, json.JSONDecodeError) as e:
            prompt += f"""

                The previous JSON was invalid.

                Validation error:
                {e}

                Generate ONLY a corrected JSON.
                """

    if not valid:
        print(f"[FAILED] {input_file.name} after {MAX_ATTEMPTS} attempts")

    output_file = OUTPUT_DIR / input_file.with_suffix(".json").name
    output_file.write_text(response, encoding="utf-8")