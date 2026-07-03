# GeoRAG: Geospatial Retrieval-Augmented Generation

A production RAG system for earth observation analysis. Query a geospatial knowledge base built from satellite imagery reports and climate/geological bulletins. Retrieves relevant context via BM25 keyword search and synthesises a structured analytical report using Llama 3.1 8B via OpenRouter.

**Live demo:** https://georag-v2.vercel.app

---

## Architecture

```
User query
    │
    ▼
BM25 Keyword Search  ──►  32 geospatial seed documents
    │                      (glacial retreat, floods, terrain deformation,
    │                       landslides, drought, permafrost, sea level rise, ...)
    ▼
Context Assembly (top-5 ranked passages)
    │
    ▼
Llama 3.1 8B (OpenRouter)  ──►  Structured intelligence report with citations
```

**Backend:** FastAPI + async job queue → deployed on Render  
**Frontend:** Next.js 14 + Tailwind → deployed on Vercel  
**Search:** BM25 (rank-bm25) — production default  
**ML (local dev only):** GeoCLIP dual-encoder (ViT + SentenceTransformer) + ChromaDB  

---

## Repository Structure

```
GeoRAG/
├── api.py                  FastAPI server (job queue, auth, CORS)
├── main.py                 CLI for local training and indexing
├── render.yaml             Render deployment config
├── requirements.txt        Production deps (BM25, FastAPI, OpenAI SDK)
├── requirements-dev.txt    ML deps for local training (torch, transformers, chromadb)
│
├── georag/
│   ├── agent.py            GeoRAGAgent — retrieval + LLM synthesis
│   ├── indexer.py          Dual-mode: BM25 (default) or ChromaDB (GEORAG_FULL=true)
│   ├── seed.py             32 geospatial seed documents
│   ├── models.py           GeoCLIP dual-encoder architecture
│   ├── train.py            Contrastive training (MNR loss)
│   └── data.py             BigEarthNet dataset downloader
│
└── frontend/
    ├── app/page.tsx        Main UI — query input, polling, report renderer
    └── vercel.json         Vercel deployment config
```

---

## Local Development

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
# add your OPENROUTER_API_KEY to .env

uvicorn api:app --reload
```

Frontend:
```bash
cd frontend
cp .env.local.example .env.local
# set NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
```

### ML Training (optional)

```bash
python main.py --setup    # download BigEarthNet dataset
python main.py --train    # train GeoCLIP model
python main.py --index    # build ChromaDB index from trained model
```

Set `GEORAG_FULL=true` to enable ChromaDB + ONNX embeddings instead of BM25.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes | OpenRouter API key |
| `API_KEY` | No | Protects write/query endpoints (empty = no auth) |
| `ALLOWED_ORIGINS` | No | CORS origins, comma-separated (default: `*`) |
| `GEORAG_FULL` | No | Set `true` to use ChromaDB instead of BM25 |

---

## API Endpoints

| Method | Path | Auth | Description |
|---|---|---|---|
| GET | `/health` | — | Health check |
| GET | `/stats` | — | Index document counts |
| POST | `/query` | Key | Submit async query, returns `job_id` |
| GET | `/query/{id}` | Key | Poll job status and result |
| GET | `/search` | Key | Raw BM25 search |
| POST | `/index/text` | Key | Add a text document |
| POST | `/index/seed` | Key | Force re-seed all 32 documents |

---

## License

MIT
