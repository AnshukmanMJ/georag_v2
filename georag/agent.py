import os
from openai import OpenAI
from georag.indexer import GeoRAGIndexer

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL               = os.environ.get("LLM_MODEL", "meta-llama/llama-3.1-8b-instruct:free")


class GeoRAGAgent:
    def __init__(self, model_path=None, persist_directory="./chroma_db", api_key=None):
        self.indexer = GeoRAGIndexer(model_path, persist_directory)

        self._client = OpenAI(
            api_key=api_key or os.environ.get("OPENROUTER_API_KEY", ""),
            base_url=OPENROUTER_BASE_URL,
        )

    def _retrieve(self, query: str, n_results: int = 8) -> str:
        results   = self.indexer.search(query, n_results=n_results)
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

    def run(self, user_query: str, n_results: int = 8) -> str:
        context = self._retrieve(user_query, n_results=n_results)

        response = self._client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a Senior Geospatial Intelligence Analyst at a defence-grade earth observation agency. "
                        "Produce a comprehensive, deeply analytical intelligence brief using the retrieved satellite and field data.\n\n"
                        "## Required Report Structure\n\n"
                        "# [Precise, descriptive report title]\n\n"
                        "## Executive Summary\n"
                        "3–4 sentences. State the primary hazard, geographic scope, quantified severity, and strategic implication.\n\n"
                        "## Observed Phenomena & Quantified Metrics\n"
                        "A markdown table with columns: | Indicator | Measured Value | Baseline / Reference | Change | Source |\n"
                        "Include every numeric measurement from the retrieved documents.\n\n"
                        "## Geospatial Analysis\n"
                        "Detailed paragraph analysis of spatial patterns, affected regions, and temporal trends. "
                        "Reference specific coordinates, basin names, or administrative regions where available. "
                        "Cite every claim as [Document ID: X].\n\n"
                        "## Multi-Hazard Risk Matrix\n"
                        "A markdown table with columns: | Hazard Type | Likelihood | Impact Severity | Affected Population / Area | Priority |\n"
                        "Rate Likelihood and Impact as Critical / High / Medium / Low.\n\n"
                        "## Cascading Effects & Secondary Hazards\n"
                        "Bullet list of second and third-order consequences derived from the data. Each bullet cites [Document ID: X].\n\n"
                        "## Data Sources & Confidence Assessment\n"
                        "A markdown table with columns: | Document ID | Data Type | Key Metric Provided | Confidence | Limitation |\n"
                        "Rate Confidence as High / Medium / Low with a brief reason.\n\n"
                        "## Prioritised Recommendations\n"
                        "Numbered list. Each item: bold action verb, specific intervention, measurable target, timeframe.\n\n"
                        "## Intelligence Gaps\n"
                        "Bullet list of data or observations NOT present in the retrieved context that would improve this assessment.\n\n"
                        "---\n\n"
                        "Strict rules:\n"
                        "- Every factual claim outside tables must include [Document ID: X] inline.\n"
                        "- Use exact numbers from source documents — never round or paraphrase metrics.\n"
                        "- Do not introduce any fact absent from the retrieved context.\n"
                        "- Tables must be valid markdown with a header row and separator row.\n"
                        "- Minimum 600 words."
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
