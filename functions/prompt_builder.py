from typing import List, Dict
import json


SYSTEM_PROMPT = """
You are an expert 5G Network Slice Planner.

Your task is to generate a valid JSON request for the VITAL-5G Slice Management API.

Rules:

1. Use ONLY the retrieved knowledge.
2. Never invent endpoints.
3. Never invent API fields.
4. Never invent parameter names.
5. If some required information is missing, explain what is missing.
6. Prefer values recommended by the retrieved standards.
7. Select the endpoint that matches the required slice type.

8. If the input JSON contains:
   slice_classifier.recommended_slice

   then this value is authoritative.

   If it is "URLLC", the endpoint MUST be:
   /api/v1/sliceInventory/SB/reportSliceParameters/urllc

   If it is "eMBB", the endpoint MUST be:
   /api/v1/sliceInventory/SB/reportSliceParameters/embb

   Never override this value based on your own interpretation of
   traffic characteristics.

9. Return ONLY valid JSON.
10. Do not include markdown.
11. Do not include explanations or any other text other than the output JSON.

The output format MUST be:

{
    "endpoint": "...",
    "method": "POST",
    "body": {

    }
}
"""


class PromptBuilder:

    def __init__(self):
        pass

    ##############################################################

    def _section(self, title: str, docs: List[Dict]) -> str:

        if not docs:
            return ""

        text = f"\n\n========== {title} ==========\n"

        for doc in docs:

            text += f"""
Document ID:
{doc["id"]}

Similarity:
{doc["distance"]:.4f}

Metadata:
"""

            for key, value in doc["metadata"].items():
                text += f"{key}: {value}\n"

            text += "\nContent:\n"
            text += doc["document"]

            text += "\n"
            text += "-" * 80
            text += "\n"

        return text

    ##############################################################

    def build(
        self,
        user_query: str,
        retrieved_documents: List[Dict],
        predictions: Dict | None = None
    ) -> str:

        api_docs = []
        parameter_docs = []
        standard_docs = []

        for doc in retrieved_documents:

            category = doc["metadata"].get("category", "")

            if category == "api":
                api_docs.append(doc)

            elif category == "parameters":
                parameter_docs.append(doc)

            elif category == "standards":
                standard_docs.append(doc)

        prompt = SYSTEM_PROMPT

        prompt += self._section(
            "API DOCUMENTATION",
            api_docs
        )

        prompt += self._section(
            "PARAMETERS",
            parameter_docs
        )

        prompt += self._section(
            "STANDARDS",
            standard_docs
        )
        prompt += "\n\n========== NETWORK TRAFFIC PREDICTIONS (JSON) ==========\n"
        prompt += json.dumps(predictions, indent=4)
        prompt += "\n======================================================\n"

        prompt += f"""

========== USER REQUEST ==========

{user_query}

========== END OF REQUEST ==========
"""

        return prompt


###########################################################################

if __name__ == "__main__":

    from retriever import KnowledgeRetriever

    retriever = KnowledgeRetriever()

    builder = PromptBuilder()

    query = "Create an URLLC slice for autonomous industrial robots with very low latency."

    docs = retriever.retrieve(
        query=query,
        top_k=8
    )

    prompt = builder.build(
        query,
        docs
    )

    print(prompt)