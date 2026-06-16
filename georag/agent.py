import os
from openai import OpenAI
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_openai import ChatOpenAI
from georag.indexer import GeoRAGIndexer

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
NEMOTRON_MODEL      = "meta-llama/llama-3.1-8b-instruct:free"

class GeoRAGAgent:
    def __init__(self, model_path=None, persist_directory="./chroma_db", api_key=None):
        self.indexer = GeoRAGIndexer(model_path, persist_directory)

        api_key = api_key or os.environ.get("OPENROUTER_API_KEY") or os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            print("Warning: OPENROUTER_API_KEY not found in environment variables.")

        self.llm = ChatOpenAI(
            model=NEMOTRON_MODEL,
            openai_api_key=api_key,
            openai_api_base=OPENROUTER_BASE_URL,
            temperature=0.1,
            max_tokens=2048,
        )

        self.tools = [
            Tool(
                name="Image Retrieval Tool",
                func=self._search_images,
                description="Takes a descriptive query and searches the visual satellite image collection for relevant geospatial patches.",
            ),
            Tool(
                name="Text Retrieval Tool",
                func=self._search_text,
                description="Takes a natural language query and searches the textual collection for relevant geological, environmental, or remote sensing reports.",
            ),
        ]

        self.agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True,
        )

        self.system_prompt = """
        You are a Geospatial Intelligence Analyst. Synthesize the provided satellite imagery and
        textual context into an objective report.
        Execute multi-hop reasoning to find missing data if necessary.
        Every claim must be cited directly.
        Use [Image ID: X] when referencing visual evidence.
        Use [Document ID: Y] when referencing textual context.
        Do not hallucinate data.
        """

    def _search_images(self, query):
        results = self.indexer.search(query, n_results=5)
        formatted = []
        for i in range(len(results["ids"][0])):
            if results["metadatas"][0][i]["type"] == "image":
                doc_id  = results["ids"][0][i]
                source  = results["metadatas"][0][i]["source"]
                score   = results["distances"][0][i]
                formatted.append(f"[Image ID: {doc_id}] (Score: {score:.4f}): [Visual context from {source}]")
        return "\n".join(formatted) if formatted else "No relevant visual context found."

    def _search_text(self, query):
        results = self.indexer.search(query, n_results=5)
        formatted = []
        for i in range(len(results["ids"][0])):
            if results["metadatas"][0][i]["type"] == "text":
                doc_id  = results["ids"][0][i]
                content = results["documents"][0][i]
                score   = results["distances"][0][i]
                formatted.append(f"[Document ID: {doc_id}] (Score: {score:.4f}): {content}")
        return "\n".join(formatted) if formatted else "No relevant textual context found."

    def run(self, user_query):
        prompt = f"{self.system_prompt}\n\nUser Input: {user_query}"
        return self.agent.run(prompt)
