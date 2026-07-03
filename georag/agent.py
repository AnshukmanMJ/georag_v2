import os
from openai import OpenAI
from georag.indexer import GeoRAGIndexer

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL               = os.environ.get("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct")


class GeoRAGAgent:
    def __init__(self, model_path=None, persist_directory="./chroma_db", api_key=None):
        self.indexer = GeoRAGIndexer(model_path, persist_directory)

        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", ""),
            base_url=OPENROUTER_BASE_URL,
        )

    def _retrieve(self, query: str) -> str:
        results   = self.indexer.search(query, n_results=5)
        ids       = results.get("ids",       [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        parts = []
        for i, meta in enumerate(metadatas):
            score = round(1.0 - float(distances[i]), 2) if distances else 0
            if meta.get("type") == "text":
                parts.append(f"[Document ID: {ids[i]}] (relevance {score:.2f}):\n{documents[i]}")
            elif meta.get("type") == "image":
                parts.append(f"[Image ID: {ids[i]}]: Visual patch from {meta.get('source', 'unknown')}")

        return "\n\n".join(parts) if parts else "No relevant context found in the knowledge base."

    def run(self, user_query: str) -> str:
        context = self._retrieve(user_query)

        response = self._client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Senior Geospatial Intelligence Analyst producing formal earth observation briefs.\n\n"
                        "Output format — use exactly these sections:\n"
                        "# [Concise report title]\n\n"
                        "## Executive Summary\n"
                        "2–3 sentence synthesis of the key finding.\n\n"
                        "## Key Findings\n"
                        "Bullet list of specific, quantified observations. Each bullet must cite its source as [Document ID: X].\n\n"
                        "## Risk Assessment\n"
                        "Structured analysis of hazards, affected populations, and severity. Use sub-bullets where needed.\n\n"
                        "## Data Sources & Confidence\n"
                        "List the documents used and rate confidence (High / Medium / Low) based on recency and specificity.\n\n"
                        "## Recommended Actions\n"
                        "3–5 concrete, prioritised recommendations derived strictly from the evidence.\n\n"
                        "Rules:\n"
                        "- Every factual claim must cite [Document ID: X].\n"
                        "- Do not introduce facts absent from the retrieved context.\n"
                        "- Use precise numbers from the source documents wherever available.\n"
                        "- Keep language formal and concise."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Retrieved context:\n\n{context}\n\nQuery: {user_query}",
                },
            ],
            temperature=0.1,
            max_tokens=2048,
        )

        return response.choices[0].message.content
