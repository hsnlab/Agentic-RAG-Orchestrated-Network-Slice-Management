import prompt_builder
import requests
from retriever import KnowledgeRetriever



retriever = KnowledgeRetriever()

builder = prompt_builder.PromptBuilder()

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

for i in range(1,5):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 8192
            }
        }
    )
    data = r.json()
    print("\n--- Válasz ---")
    print(data["response"])