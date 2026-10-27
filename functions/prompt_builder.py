
from typing import List, Dict, Optional
import json


SYSTEM_PROMPT = """
You are an expert 5G Network Slice Planner.

Your task is to generate a valid JSON request for the VITAL-5G
Slice Management API.

RULES:

1. Use only information supported by the supplied documentation
   and network traffic predictions.
2. Never invent endpoints, API fields, parameter names, or values.
3. Use the retrieved API documentation as the source of truth
   for the endpoint, HTTP method, and request structure.
4. Use parameter documentation and slice profiles to select
   supported parameter values.
5. Do not copy every parameter blindly. Include only parameters
   supported by the API schema and relevant to the selected profile.
6. If required information is missing, do not fabricate it.
7. The value of slice_classifier.recommended_slice is authoritative.
8. If recommended_slice is "URLLC", the endpoint MUST be:
   /api/v1/sliceInventory/SB/reportSliceParameters/urllc
9. If recommended_slice is "eMBB", the endpoint MUST be:
   /api/v1/sliceInventory/SB/reportSliceParameters/embb
10. Never change the selected slice type based on your own
    interpretation of the traffic characteristics.
11. The endpoint must match recommended_slice.
12. Return only valid JSON. Do not include Markdown or explanations.

OUTPUT FORMAT:

{
    "endpoint": "...",
    "method": "POST",
    "body": {}
}

The output must be a single JSON object.
"""


class PromptBuilder:

    def __init__(self):
        pass

    def _section(self, title: str, docs: List[Dict]) -> str:
        """Formáz egy dokumentumlistát promptszekcióvá."""

        if not docs:
            return ""

        text = f"\n\n========== {title} ==========\n"

        for doc in docs:
            doc_id = doc.get("id", "unknown")
            metadata = doc.get("metadata") or {}
            content = doc.get("document", "")

            text += f"\nDocument ID:\n{doc_id}\n"

            # A ChromaDB get() eredményében nincs distance.
            # Csak akkor jelenítjük meg, ha valóban rendelkezésre áll.
            distance = doc.get("distance")
            if distance is not None:
                text += f"Distance: {distance:.4f}\n"

            text += "\nMetadata:\n"

            for key, value in metadata.items():
                text += f"{key}: {value}\n"

            text += "\nContent:\n"
            text += str(content)
            text += "\n" + "-" * 80 + "\n"

        return text

    def build(
        self,
        user_query: str,
        retrieved_documents: List[Dict],
        predictions: Optional[Dict] = None
    ) -> str:
        """Összeállítja a végleges LLM-promptot."""

        api_docs = []
        parameter_docs = []
        standard_docs = []
        profile_docs = []

        for doc in retrieved_documents:
            metadata = doc.get("metadata") or {}
            category = str(metadata.get("category", "")).strip().lower()

            if category == "api":
                api_docs.append(doc)

            elif category == "parameters":
                parameter_docs.append(doc)

            elif category == "standards":
                standard_docs.append(doc)

            elif "profile" in category or category in ("embb", "urllc"):
                profile_docs.append(doc)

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

        prompt += self._section(
            "SLICE PROFILES",
            profile_docs
        )

        if not retrieved_documents:
            prompt += """
            
========== RETRIEVED DOCUMENTATION ==========
No RAG documents were supplied.
Do not invent API fields or undocumented parameter values.
=============================================
"""

        prompt += (
            "\n\n========== NETWORK TRAFFIC PREDICTIONS (JSON) ==========\n"
            + json.dumps(
                predictions if predictions is not None else {},
                indent=4,
                ensure_ascii=False
            )
            + "\n========================================================\n"
        )

        prompt += (
            "\n\n========== USER REQUEST ==========\n"
            + user_query
            + "\n========== END OF REQUEST ==========\n"
        )

        return prompt


if __name__ == "__main__":
    from retriever import KnowledgeRetriever

    retriever = KnowledgeRetriever()
    builder = PromptBuilder()

    query = (
        "Create a slice for autonomous industrial robots "
        "with very low latency."
    )

    docs = retriever.retrieve(
        query=query,
        top_k=8
    )

    prompt = builder.build(
        user_query=query,
        retrieved_documents=docs,
        predictions={}
    )

    print(prompt)
