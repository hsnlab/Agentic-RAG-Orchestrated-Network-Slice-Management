from pathlib import Path
import json
import requests

from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder
from pydantic import ValidationError
from models import EmbbRequest, UrllcRequest
from config import OLLAMA_URL, MODEL


retriever = KnowledgeRetriever()
builder = PromptBuilder()

MAX_ATTEMPTS = 7


def generate_slice(user_query: str, traffic_data: dict, top_k: int = 10):

    docs = retriever.retrieve(
        query=user_query,
        top_k=top_k
        
    )
    print("\nRetrieved documents:")
    for doc in docs:
        print(f"- {doc['id']}.json")
    print()

    prompt = builder.build(
        user_query,
        retrieved_documents=docs,
        predictions=traffic_data
    )

    for attempt in range(MAX_ATTEMPTS):

        r = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_ctx": 8192
                }
            }
        )

        response = r.json()["response"]
        print(response[:1000])

        try:

            data = json.loads(response)

            if data["endpoint"].endswith("/embb"):
                EmbbRequest.model_validate(data)

            elif data["endpoint"].endswith("/urllc"):
                UrllcRequest.model_validate(data)
            
            print(f"Valid JSON generated after {attempt+1} attempt(s).")

            return data

        except (ValidationError, json.JSONDecodeError) as e:

            prompt += f"""

The previous JSON was invalid.

Validation error:
{e}

Generate ONLY a corrected JSON.
"""

    raise RuntimeError(
        f"Could not generate valid JSON after {MAX_ATTEMPTS} attempts."
    )


if __name__ == "__main__":

    query = "Create 5 URLLC slices for different use cases."

    result = generate_slice(query)

    print(json.dumps(result, indent=4))