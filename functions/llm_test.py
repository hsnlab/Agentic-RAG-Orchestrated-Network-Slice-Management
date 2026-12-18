import json
import requests

from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder
from pydantic import ValidationError
from models import SliceUEAttachRequest
from config import OLLAMA_URL, MODEL


retriever = KnowledgeRetriever()
builder = PromptBuilder()

MAX_ATTEMPTS = 5


def generate_attach_request(
    user_query: str,
    traffic_data: dict,
    imsi: str,
    slice_id: str,
    top_k: int = 12
):

    # =========================================================
    # 1. RAG dokumentumok lekérése
    # =========================================================

    docs = retriever.retrieve(
        query=user_query,
        top_k=top_k
    )

    print("\nRetrieved documents:")

    for doc in docs:
        print(f"- {doc['id']}.json")

    print()

    # =========================================================
    # 2. Prompt felépítése
    # =========================================================

    prompt = builder.build(
        user_query,
        retrieved_documents=docs,
        predictions=traffic_data
    )

    # =========================================================
    # 3. Fix IMSI + sliceId
    # =========================================================

    prompt += f"""

The application has already selected the slice.

IMSI: {imsi}
sliceId: {slice_id}

Determine only:
usedDataRateUL
usedDataRateDL

Return ONLY JSON:

{{
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
}}
"""

    # =========================================================
    # 4. LLM meghívása
    # =========================================================

    for attempt in range(MAX_ATTEMPTS):

        print(
            f"\nLLM attempt "
            f"{attempt + 1}/{MAX_ATTEMPTS}"
        )

        try:

            r = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        # The prompt (rules + retrieved knowledge +
                        # prediction) is ~5,100 tokens. ollama cuts a
                        # prompt longer than num_ctx to its last
                        # num_ctx/2 tokens, which drops the rules.
                        "num_ctx": 8192
                    }
                },
                timeout=120
            )

            r.raise_for_status()

            response = r.json()["response"]

            print("\nLLM response:")
            print(response[:1000])

            # =================================================
            # 5. JSON kinyerése a válaszból
            # =================================================

            start = response.find("{")
            end = response.rfind("}") + 1

            if start == -1 or end == 0:

                raise ValueError(
                    "No JSON object found in LLM response."
                )

            json_text = response[start:end]

            print("\nExtracted JSON:")
            print(json_text)

            data = json.loads(json_text)

            # =================================================
            # 6. IMSI + sliceId Python oldalon fixálva
            # =================================================

            data["imsi"] = imsi
            data["sliceId"] = slice_id

            # =================================================
            # 7. Pydantic validáció
            # =================================================

            validated = SliceUEAttachRequest.model_validate(
                data
            )

            print(
                f"\nValid JSON generated after "
                f"{attempt + 1} attempt(s)."
            )

            print("\nFinal attach request:")

            print(
                json.dumps(
                    validated.model_dump(),
                    indent=4
                )
            )

            return validated.model_dump()

        # =====================================================
        # JSON / Pydantic hiba
        # =====================================================

        except (
            ValidationError,
            json.JSONDecodeError,
            ValueError
        ) as e:

            print(
                f"Invalid LLM response: {e}"
            )

            prompt += f"""

Previous response was invalid.

Return ONLY:

{{
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
}}
"""

        # =====================================================
        # Ollama kapcsolat hiba
        # =====================================================

        except requests.exceptions.RequestException as e:

            print(
                f"LLM request failed: {e}"
            )

    # =========================================================
    # 8. Sikertelen próbálkozások
    # =========================================================

    raise RuntimeError(
        f"Could not generate valid JSON after "
        f"{MAX_ATTEMPTS} attempts."
    )
