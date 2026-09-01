from typing import List, Dict
import json


SYSTEM_PROMPT = """
You are an expert 5G Network Slice Planner.

Your task is to determine the used data rates for a Slice UE attach request.

The final request has exactly this structure:

{
    "imsi": "...",
    "sliceId": "...",
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
}

Rules:

1. Use ONLY the retrieved knowledge and the provided traffic prediction.
2. Do NOT invent API fields.
3. Do NOT generate a slice creation request.
4. Do NOT generate an endpoint.
5. Do NOT generate method information.
6. The imsi and sliceId values are provided by the user/application and MUST NOT be changed.
7. Your task is ONLY to determine:
   - usedDataRateUL
   - usedDataRateDL
8. Use the retrieved knowledge and traffic predictions to determine appropriate values.
9. usedDataRateUL and usedDataRateDL must be numeric values.
10. Return ONLY valid JSON.
11. Do not include markdown.
12. Do not include explanations.

The output format MUST be:

{
    "imsi": "...",
    "sliceId": "...",
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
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