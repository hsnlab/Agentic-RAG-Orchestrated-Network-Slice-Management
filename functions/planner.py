import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from retriever import KnowledgeRetriever
from prompt_builder import PromptBuilder

load_dotenv()


class SlicePlanner:

    def __init__(self):

        self.client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY")
        )

        self.retriever = KnowledgeRetriever()

        self.prompt_builder = PromptBuilder()

    ##############################################################

    def plan(
        self,
        user_request: str,
        top_k: int = 8
    ):

        # ---------------------------------------------------------
        # Retrieve knowledge
        # ---------------------------------------------------------

        documents = self.retriever.retrieve(
            user_request,
            top_k=top_k
        )

        # ---------------------------------------------------------
        # Build prompt
        # ---------------------------------------------------------

        prompt = self.prompt_builder.build(
            user_request,
            documents
        )

        # ---------------------------------------------------------
        # Call GPT
        # ---------------------------------------------------------

        response = self.client.chat.completions.create(

            model="gpt-4.1",

            temperature=0,

            messages=[

                {
                    "role": "user",
                    "content": prompt
                }

            ]

        )

        content = response.choices[0].message.content

        # ---------------------------------------------------------
        # Try parsing JSON
        # ---------------------------------------------------------

        try:

            return json.loads(content)

        except json.JSONDecodeError:

            return {
                "error": "Model did not return valid JSON.",
                "raw_response": content
            }


##################################################################

if __name__ == "__main__":

    planner = SlicePlanner()

    result = planner.plan(

        """
        Create an URLLC slice for autonomous industrial robots.

        The latency should be minimal.

        Communication should use UDP.

        Expected throughput is around 50 Mbps.
        """

    )

    print(json.dumps(result, indent=4))