from typing import List, Dict
import json


SYSTEM_PROMPT = """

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

2. Only generate a json without explanation.

3. Your task is ONLY to determine:
   - usedDataRateUL
   - usedDataRateDL

4. usedDataRateUL and usedDataRateDL must be numeric values in Mbps.

5. total_fwd_bytes is the primary indicator of relative downlink
   traffic volume.

6. total_bwd_bytes is the primary indicator of relative uplink
   traffic volume.

7. Higher relative total_fwd_bytes should generally result in a
    higher usedDataRateDL.

8. Higher relative total_bwd_bytes should generally result in a
    higher usedDataRateUL.

9. If total_fwd_bytes is significantly higher than total_bwd_bytes,
    usedDataRateDL should generally be higher than usedDataRateUL.

10. If total_bwd_bytes is significantly higher than total_fwd_bytes,
    usedDataRateUL should generally be increased relative to
    usedDataRateDL.

11. Do NOT interpret total_fwd_bytes or total_bwd_bytes directly
    as Mbps. They are prediction/model features.

12. latency_proxy and jitter_proxy are supporting traffic
    characteristics. Do not directly convert them to Mbps.

13. packet_length_mean, packet_length_std and packet_length_variance
    are supporting traffic characteristics. They should not
    independently determine the data rates.

14. When similar examples exist in the retrieved knowledge,
    prefer values with a similar traffic pattern.

15. Use the default/reference values from the knowledge base as
    reference points, not as mandatory fixed values.

16. Do not arbitrarily select extremely high data rates when the
    predicted traffic volume is low.

17. Return ONLY valid JSON.

18. Do not include markdown.

19. Do not include explanations.

The output format has to look like this, but you should set the usedDataRateDL and UL values to the predicted values:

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
