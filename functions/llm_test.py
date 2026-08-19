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

MAX_ATTEMPTS = 50


def generate_slice(user_query: str, traffic_data: dict, top_k: int = 10):

    docs = retriever.retrieve(
        query=user_query,
        top_k=top_k
        
    )
    print("\nRetrieved documents:")
    for doc in docs:
        print(f"- {doc['id']}.json")
    print()

    recommended_slice = (
    traffic_data
    .get("slice_classifier", {})
    .get("recommended_slice")
)

    if recommended_slice not in ("URLLC", "eMBB"):
        raise ValueError(
            f"Invalid recommended_slice: {recommended_slice}"
        )

    forced_query = f"""
    {user_query}

    IMPORTANT SLICE SELECTION RULE:

    The input JSON contains a slice_classifier.recommended_slice field.

    Its value is:

    {recommended_slice}

    You MUST use this value as the slice type.

    If the value is "URLLC", you MUST generate the URLLC endpoint.

    If the value is "eMBB", you MUST generate the eMBB endpoint.
    override, reinterpret, recalculate, or question this value.

    The slice_classifier.recommended_slice value has absolute priority
    over any other traffic characteristics, retrieved knowledge,
    simil
    DO NOT arity results, or your own reasoning.

    Therefore:

    recommended_slice = {recommended_slice}

    The generated endpoint MUST correspond to this slice type.
    """

    prompt = builder.build(
        forced_query,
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