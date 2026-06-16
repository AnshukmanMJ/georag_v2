import os
from langchain.agents import initialize_agent, Tool, AgentType
from langchain_google_genai import ChatGoogleGenerativeAI
from georag.indexer import GeoRAGIndexer

class GeoRAGAgent:
    def __init__(self, model_path=None, persist_directory="./chroma_db", google_api_key=None):
        self.indexer = GeoRAGIndexer(model_path, persist_directory)
        
        # Ensure API key is set
        if google_api_key:
            os.environ["GOOGLE_API_KEY"] = google_api_key
        elif "GOOGLE_API_KEY" not in os.environ:
            print("Warning: GOOGLE_API_KEY not found in environment variables.")
            
        # Initialize Gemini LLM
        self.llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.1)
        
        # Phase 5: Define separate tools for Image and Text Retrieval
        self.tools = [
            Tool(
                name="Image Retrieval Tool",
                func=self._search_images,
                description="Takes a descriptive query (e.g., 'Satellite view of expanding glacial lakes in the Himalayas') and searches the visual image collection for relevant satellite patches."
            ),
            Tool(
                name="Text Retrieval Tool",
                func=self._search_text,
                description="Takes a natural language query and searches the textual collection for relevant technical, geological, or environmental reports and documents."
            )
        ]
        
        self.agent = initialize_agent(
            tools=self.tools,
            llm=self.llm,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True,
            handle_parsing_errors=True
        )
        
        # Phase 5: Strict generation and grounding prompt
        self.system_prompt = """
        You are a Geospatial Intelligence Analyst. Synthesize the provided images and textual context into an objective report. 
        Execute a multi-hop reasoning loop to find missing data if necessary.
        Every claim must be cited directly. 
        Use [Image ID: X] when referencing visual evidence.
        Use [Document ID: Y] when referencing textual context.
        Do not hallucinate data.
        """
        
    def _search_images(self, query):
        """Searches specifically for image embeddings based on a text query."""
        results = self.indexer.search(query, n_results=5)
        formatted_results = []
        for i in range(len(results['ids'][0])):
            if results['metadatas'][0][i]['type'] == 'image':
                doc_id = results['ids'][0][i]
                source = results['metadatas'][0][i]['source']
                distance = results['distances'][0][i]
                formatted_results.append(f"[Image ID: {doc_id}] (Score: {distance:.4f}): [Visual context matching query from {source}]")
        return "\n".join(formatted_results) if formatted_results else "No relevant visual context found."

    def _search_text(self, query):
        """Searches specifically for text documents based on a text query."""
        results = self.indexer.search(query, n_results=5)
        formatted_results = []
        for i in range(len(results['ids'][0])):
            if results['metadatas'][0][i]['type'] == 'text':
                doc_id = results['ids'][0][i]
                content = results['documents'][0][i]
                distance = results['distances'][0][i]
                formatted_results.append(f"[Document ID: {doc_id}] (Score: {distance:.4f}): {content}")
        return "\n".join(formatted_results) if formatted_results else "No relevant textual context found."

    def run(self, user_query):
        prompt = f"{self.system_prompt}\n\nUser Input: {user_query}"
        return self.agent.run(prompt)

if __name__ == "__main__":
    agent = GeoRAGAgent()
    # response = agent.run("Analyze how recent glacial melt correlates with localized downstream flooding documented in 2024 reports.")
    # print(response)
