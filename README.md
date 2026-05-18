## GeoRAG: Multi-Modal Retrieval-Augmented Generation for Earth Observation

GeoRAG is a multi-modal Retrieval-Augmented Generation (RAG) system that connects unstructured textual summaries (geological studies, weather reports, climate alerts) with satellite imagery.

By fine-tuning a dual-encoder network (`GeoCLIP`), this system maps text blocks and Sentinel-2 satellite image patches into the exact same vector space. This unified representation enables cross-modal semantic search, allowing a language model to retrieve matching spatial imagery and text contexts to generate factually grounded environmental analytical briefs.

---

## System Workflow

The pipeline is organized into three operational stages:

1. **Contrastive Training**: A Vision Transformer (ViT) and a Text Transformer extract image and text features. Custom projection layers translate these features into matching vector shapes, which are optimized via symmetric contrastive loss.
2. **Database Indexing**: The fine-tuned model processes your data library to generate dense embeddings, which are stored inside a fast, in-memory Qdrant vector database.
3. **Grounded Inference**: A user inputs a natural language question. The system encodes the query to search the vector database, pulls the most relevant multi-modal context blocks, and injects them into a generative language model to ensure an accurate answer.

---

## Repository Structure

```text
GeoRAG/
│
├── .gitignore              
├── requirements.txt        
├── README.md                
├── main.py                  
│
└── src/                     
    ├── __init__.py          
    ├── architecture.py      
    ├── objective.py         
    ├── database.py          
    └── pipeline.py          

```

---

## Setup & Execution

### Environment Configuration

Initialize your Python environment and install the verified project packages:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

```

### End-to-End Execution RAG Pipeline

Run the comprehensive pipeline workflow directly through the central controller script. This will automatically stream training samples from the `BigEarthNet.txt` repository, index the vector database, and execute a sample RAG prompt:

```bash
python main.py

```

### Scaling to Google Colab (Cloud T4 GPU)

Because the data pipeline streams inputs on-the-fly, you do not need to download huge image files locally. To scale training smoothly on a cloud GPU, pull the repository directly into your notebook session:

```python
!git clone https://github.com/YOUR_USERNAME/GeoRAG.git
%cd GeoRAG
!pip install -r requirements.txt -q
!python main.py

```

---

## Vector Space Database Schema

Data targets are stored side-by-side as distinct points in a Qdrant collection using structured payload JSON structures:

```json
{
  "id": 42,
  "vector": [0.0152, -0.0241, 0.0789, "... 768 float values"],
  "payload": {
    "type": "text",
    "content": "Satellite overview tracks fields containing dense green forest canopies and mixed agricultural crop terrain.",
    "patch_id": "Patch_ID_21"
  }
}

```

---

## License

Distributed under the permissive terms of the MIT License specifications.

---