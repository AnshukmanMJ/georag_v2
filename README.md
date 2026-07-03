# GeoRAG: Geospatial Retrieval-Augmented Generation

A production RAG system for earth observation analysis. Query a geospatial knowledge base built from satellite imagery reports and climate/geological bulletins. Retrieves the top-8 BM25-ranked passages and synthesises a 7-section structured intelligence brief using Llama 3.3 70B via OpenRouter.

**Live demo:** https://georag-v2.vercel.app

---

## Architecture

```
User query
    │
    ▼
BM25 Keyword Search  ──►  32 geospatial seed documents
    │                      (glacial retreat, GLOFs, floods, terrain deformation,
    │                       landslides, drought, permafrost, polar ice, sea level
    │                       rise, coastal erosion, groundwater, volcanoes, ...)
    ▼
Context Assembly (top-8 ranked passages with relevance scores)
    │
    ▼
Llama 3.3 70B (OpenRouter)
    │
    ▼
7-section intelligence brief
  ├── Executive Summary
  ├── Observed Phenomena & Quantified Metrics  [table]
  ├── Geospatial Analysis
  ├── Multi-Hazard Risk Matrix                 [table]
  ├── Cascading Effects & Secondary Hazards
  ├── Data Sources & Confidence Assessment     [table]
  └── Prioritised Recommendations + Intelligence Gaps
```

**Backend:** FastAPI + async job queue → Render (auto-deploy on push)  
**Frontend:** Next.js 14.2.29 + Tailwind → Vercel (auto-deploy on push)  
**Search:** BM25 (`rank-bm25`) — production default  
**ML (local dev only):** GeoCLIP dual-encoder (ViT + SentenceTransformer) + ChromaDB  

---

## Report Output

Each query produces a structured brief with inline `[Document ID: X]` citations, three auto-rendered markdown tables, numbered recommendations, and an intelligence gaps section listing what data was absent from the retrieved context.

Client-side timeout: 120 seconds. Jobs survive backend restarts only within the same process lifetime (in-memory store).

---

## Repository Structure

```
GeoRAG/
├── api.py                  FastAPI server (async job queue, CORS)
├── main.py                 CLI for local training and indexing
├── render.yaml             Render deployment config
├── requirements.txt        Production deps (BM25, FastAPI, OpenAI SDK)
├── requirements-dev.txt    ML deps for local training (torch, transformers, chromadb)
│
├── georag/
│   ├── agent.py            GeoRAGAgent — BM25 retrieval + Llama 3.3 70B synthesis
│   ├── indexer.py          Dual-mode: BM25 (default) or ChromaDB (GEORAG_FULL=true)
│   ├── seed.py             32 geospatial seed documents across 15 hazard domains
│   ├── models.py           GeoCLIP dual-encoder architecture (ViT + SentenceTransformer)
│   ├── train.py            Contrastive training with symmetric MNR loss
│   └── data.py             BigEarthNet dataset downloader (requires dev deps)
│
└── frontend/
    ├── app/page.tsx        Query UI — submission, 2s polling, table renderer, timeout
    ├── app/layout.tsx      Page metadata
    └── vercel.json         Vercel deployment config
```

---

## Local Development

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env
# add OPENROUTER_API_KEY to .env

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

### ML Training (optional, requires GPU recommended)

```bash
python main.py --setup    # stream BigEarthNet dataset from HuggingFace
python main.py --train    # train GeoCLIP with MNR contrastive loss
python main.py --index    # build index from trained model weights
```

Set `GEORAG_FULL=true` to activate ChromaDB + ONNX semantic search instead of BM25.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes | OpenRouter API key (get one at openrouter.ai) |
| `ALLOWED_ORIGINS` | No | Comma-separated CORS origins (default: `*`) |
| `LLM_MODEL` | No | Override LLM model slug (default: `meta-llama/llama-3.3-70b-instruct`) |
| `GEORAG_FULL` | No | Set `true` to use ChromaDB instead of BM25 |

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/stats` | Index document counts and readiness |
| POST | `/query` | Submit async query — returns `job_id` |
| GET | `/query/{id}` | Poll job status and retrieve completed report |
| GET | `/search` | Raw BM25 search with relevance scores |
| POST | `/index/text` | Add a text document to the index |
| POST | `/index/seed` | Force re-seed all 32 documents |

---

## License

MIT
