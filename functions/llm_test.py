import json
import requests

from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder
from pydantic import ValidationError
from models import SliceUEAttachRequest
from config import OLLAMA_URL, MODEL


retriever = KnowledgeRetriever()
builder = PromptBuilder()

MAX_ATTEMPTS = 10


def generate_attach_request(
    user_query: str,
    traffic_data: dict,
    imsi: str,
    slice_id: str,
    top_k: int = 10
):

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

    prompt += f"""

========== FIXED REQUEST VALUES ==========

The application has already determined these values.

imsi:
{imsi}

sliceId:
{slice_id}

You MUST use these exact values.
Do not modify them.

Your ONLY task is to determine:
- usedDataRateUL
- usedDataRateDL

========== END FIXED VALUES ==========
"""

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
            },
            timeout=120
        )

        r.raise_for_status()

        response = r.json()["response"]

        print(response[:1000])

        try:

            data = json.loads(response)

            # Python oldalon rákényszerítjük
            # az imsi és sliceId értékeket
            data["imsi"] = imsi
            data["sliceId"] = slice_id

            validated = SliceUEAttachRequest.model_validate(data)

            print(
                f"Valid JSON generated after {attempt + 1} attempt(s)."
            )

            return validated.model_dump()

        except (ValidationError, json.JSONDecodeError) as e:

            prompt += f"""

The previous JSON was invalid.

Validation error:
{e}

Generate ONLY corrected JSON.

The required format is:

{{
    "imsi": "{imsi}",
    "sliceId": "{slice_id}",
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
}}
"""

    raise RuntimeError(
        f"Could not generate valid JSON after {MAX_ATTEMPTS} attempts."
    )
