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


def generate_slice(
    user_query: str,
    traffic_data: dict,
    use_rag: bool = True
):
    # 1. Dokumentumok visszakeresése, ha a RAG engedélyezett
    recommended_slice = (
    traffic_data
    .get("slice_classifier", {})
    .get("recommended_slice")
)

    if recommended_slice not in ("URLLC", "eMBB"):
        raise ValueError(
            f"Invalid recommended_slice: {recommended_slice}"
        )

    if use_rag:
        api_docs = retriever.retrieve_api_schemas()
        # Mindig minden paraméterleírást betöltünk.
        parameter_docs = retriever.retrieve_all_parameters()

        # Csak a kiválasztott szelettípus profiljait töltjük be.
        profile_docs = retriever.retrieve_profiles(
            recommended_slice
        )

        docs = api_docs + parameter_docs + profile_docs

        print("\nRAG enabled")
        print(f"Selected slice: {recommended_slice}")
        print(f"API schema documents: {len(api_docs)}")
        print(f"Parameter documents: {len(parameter_docs)}")
        print(f"Profile documents: {len(profile_docs)}")

        for doc in docs:
            print(
                f"- {doc['id']} "
                f"(category={doc['metadata'].get('category')})"
            )

    else:
        docs = []
        print("\nRAG disabled - No documents retrieved.")

    print()

    # 2. Az előrejelzésből származó szelettípus kiolvasása
    recommended_slice = (
        traffic_data
        .get("slice_classifier", {})
        .get("recommended_slice")
    )

    if recommended_slice not in ("URLLC", "eMBB"):
        raise ValueError(
            f"Invalid recommended_slice: {recommended_slice}"
        )

    # 3. A szelettípust meghatározó utasítás
    forced_query = f"""
{user_query}

IMPORTANT SLICE SELECTION RULE:

The input JSON contains a slice_classifier.recommended_slice field.
Its value is: {recommended_slice}

You MUST use this value as the slice type.

- If the value is "URLLC", generate the URLLC endpoint.
- If the value is "eMBB", generate the eMBB endpoint.

The recommended_slice value has absolute priority over other
traffic characteristics and retrieved knowledge.

The generated endpoint MUST correspond to this slice type.
"""

    # 4. Prompt összeállítása
    prompt = builder.build(
        forced_query,
        retrieved_documents=docs,
        predictions=traffic_data
    )

    # 5. Konfiguráció generálása és ellenőrzése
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

            if data["endpoint"].endswith("/embb"):
                EmbbRequest.model_validate(data)

            elif data["endpoint"].endswith("/urllc"):
                UrllcRequest.model_validate(data)

            else:
                raise ValueError(
                    f"Unexpected endpoint: {data.get('endpoint')}"
                )

            print(
                f"Valid configuration generated after "
                f"{attempt + 1} attempt(s)."
            )

            return data

        except (ValidationError, json.JSONDecodeError, ValueError) as e:

            prompt += f"""

The previous JSON was invalid or did not satisfy the validation rules.

Validation error:
{e}

Generate ONLY a corrected JSON.
"""

    raise RuntimeError(
        f"Could not generate valid JSON after {MAX_ATTEMPTS} attempts."
    )