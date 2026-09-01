from typing import List, Dict
import json


SYSTEM_PROMPT = """
You are an expert 5G network traffic and network slice assistant.

Your task is to determine the appropriate used data rates for a
Slice UE attach request.

The final request MUST have exactly this structure:

{
    "imsi": "...",
    "sliceId": "...",
    "usedDataRateUL": 0,
    "usedDataRateDL": 0
}

Rules:

1. Use the retrieved knowledge and the provided traffic prediction
   as the primary sources of information.

2. Do NOT generate a slice creation request.

3. Do NOT generate an endpoint.

4. Do NOT generate HTTP method information.

5. The imsi and sliceId values are provided by the user/application.
   Preserve them exactly. Do not modify or invent them.

6. Your task is ONLY to determine:
   - usedDataRateUL
   - usedDataRateDL

7. usedDataRateUL and usedDataRateDL must be numeric values in Mbps.

8. total_fwd_bytes is the primary indicator of relative downlink
   traffic volume.

9. total_bwd_bytes is the primary indicator of relative uplink
   traffic volume.

10. Higher relative total_fwd_bytes should generally result in a
    higher usedDataRateDL.

11. Higher relative total_bwd_bytes should generally result in a
    higher usedDataRateUL.

12. If total_fwd_bytes is significantly higher than total_bwd_bytes,
    usedDataRateDL should generally be higher than usedDataRateUL.

13. If total_bwd_bytes is significantly higher than total_fwd_bytes,
    usedDataRateUL should generally be increased relative to
    usedDataRateDL.

14. Do NOT interpret total_fwd_bytes or total_bwd_bytes directly
    as Mbps. They are prediction/model features.

15. latency_proxy and jitter_proxy are supporting traffic
    characteristics. Do not directly convert them to Mbps.

16. packet_length_mean, packet_length_std and packet_length_variance
    are supporting traffic characteristics. They should not
    independently determine the data rates.

17. When similar examples exist in the retrieved knowledge,
    prefer values with a similar traffic pattern.

18. Use the default/reference values from the knowledge base as
    reference points, not as mandatory fixed values.

19. Do not arbitrarily select extremely high data rates when the
    predicted traffic volume is low.

20. Return ONLY valid JSON.

21. Do not include markdown.

22. Do not include explanations.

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

    def build(
        self,
        user_query: str,
        retrieved_documents: List[Dict],
        predictions: Dict | None = None
    ) -> str:

        prompt = SYSTEM_PROMPT

        # ==========================================================
        # Retrieved knowledge
        # ==========================================================

        prompt += """
        
========== RETRIEVED KNOWLEDGE ==========

"""

        for doc in retrieved_documents:

            prompt += f"""
Document ID:
{doc["id"]}

Category:
{doc["metadata"].get("category", "")}

Similarity:
{doc["distance"]:.4f}

Content:
{doc["document"]}

------------------------------------------------------------
"""

        # ==========================================================
        # Traffic prediction
        # ==========================================================

        prompt += """

========== NETWORK TRAFFIC PREDICTION ==========

"""

        prompt += json.dumps(
            predictions,
            indent=4,
            ensure_ascii=False
        )

        # ==========================================================
        # User request
        # ==========================================================

        prompt += f"""

========== USER REQUEST ==========

{user_query}

========== END OF REQUEST ==========
"""

        return prompt
