# GeoRAG: Geospatial Retrieval-Augmented Generation

> A production RAG system for earth observation analysis — combining BM25 keyword retrieval over a curated satellite-imagery knowledge base with Llama 3.1 8B to generate structured, citation-grounded intelligence briefs across 15 geospatial hazard domains.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14.2.29-black?style=flat&logo=next.js&logoColor=white)
![OpenRouter](https://img.shields.io/badge/OpenRouter-Llama_3.1_8B-a78bfa?style=flat)
![Render](https://img.shields.io/badge/Backend-Render-46E3B7?style=flat)
![Vercel](https://img.shields.io/badge/Frontend-Vercel-black?style=flat&logo=vercel)
![License](https://img.shields.io/badge/license-MIT-green?style=flat)

**Live demo:** https://georag-v2.vercel.app

---

## Overview

GeoRAG answers complex earth observation queries by retrieving the most relevant passages from a curated geospatial knowledge base and synthesising them into a formal 7-section intelligence brief — complete with quantified metrics tables, multi-hazard risk matrices, and confidence-rated source assessments.

The system is built around two independently operable retrieval backends:

- **BM25 (production default)** — pure-Python keyword retrieval via `rank-bm25`. Zero ML dependencies at runtime, sub-5 MB memory footprint, deploys on Render free tier (512 MB). Seeds automatically on startup from 32 curated documents spanning 15 hazard domains.
- **ChromaDB + GeoCLIP (local dev, `GEORAG_FULL=true`)** — semantic vector search powered by a custom dual-encoder (ViT-Base-Patch16 + `all-mpnet-base-v2`) trained with symmetric Multiple Negatives Ranking loss on BigEarthNet satellite image–text pairs. Enables cross-modal retrieval: query with text, retrieve matching satellite imagery patches and vice versa.

The project answers: *"How do you build a deployable geospatial RAG system that produces analytical-grade reports — not just chat responses — without requiring a GPU or exceeding a free cloud tier's memory limit?"*

---

## Architecture

```
User query
    │
    ▼
┌──────────────────────────────────────────────────────┐
│  BM25 Keyword Search                                 │
│  rank-bm25 Okapi BM25 scoring over 32 seed docs     │
│  Returns top-8 passages with relevance scores        │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Context Assembly                                    │
│  Formats passages as [Document ID: X] (score) blocks │
│  Passes to LLM with structured system prompt         │
└──────────────────────┬───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Llama 3.1 8B  (OpenRouter)                         │
│  temperature=0.1 · max_tokens=2048                   │
│  Strict citation rules — no hallucinated facts       │
└──────────────────────┬───────────────────────────────┘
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

**Backend:** FastAPI + async job queue → Render (auto-deploy on push to `main`)  
**Frontend:** Next.js 14.2.29 + Tailwind CSS → Vercel (auto-deploy on push to `main`)  
**Search:** BM25 (`rank-bm25`) — production default  
**ML:** GeoCLIP dual-encoder (local dev only, `GEORAG_FULL=true`)

---

## Report Format

Each query produces a formal intelligence brief. The system prompt mandates:

| Section | Content |
|---|---|
| **Executive Summary** | 3–4 sentence synthesis: hazard, scope, severity, strategic implication |
| **Observed Phenomena & Metrics** | Markdown table: Indicator / Measured Value / Baseline / Change / Source |
| **Geospatial Analysis** | Paragraph: spatial patterns, affected regions, temporal trends, all cited |
| **Multi-Hazard Risk Matrix** | Markdown table: Hazard / Likelihood / Impact / Population / Priority |
| **Cascading Effects** | Cited bullet list of second and third-order consequences |
| **Data Sources & Confidence** | Markdown table: Doc ID / Type / Metric / Confidence / Limitation |
| **Recommendations + Gaps** | Numbered actions + bullets listing missing data not in retrieved context |

Citations are inline `[Document ID: X]` — every factual claim is traceable. The frontend `GeoReport` component renders all three markdown tables, numbered lists, bold text, and citation superscripts natively.

---

## Knowledge Base

32 seed documents across 15 geospatial hazard domains, auto-indexed on startup:

| Domain | Documents | Key Metrics Covered |
|---|---|---|
| Glacial retreat | 3 | Ice loss rates, area shrinkage, melt season extension |
| GLOFs / jökulhlaups | 2 | Lake inventory, peak discharge, trigger mechanisms |
| Flooding | 3 | Inundation extent, discharge increase, early warning lead time |
| Terrain deformation | 2 | Fault displacement, subsidence rates, coseismic rupture |
| Landslides | 2 | Rainfall thresholds, InSAR creep velocity, hazard area |
| Vegetation & deforestation | 3 | NDVI loss, fragmentation index, carbon flux |
| Urban heat islands | 3 | UHI intensity, impervious surface fraction, coastal encroachment |
| Ocean & sea surface | 2 | SST anomalies, coral bleaching, cyclone intensification |
| Drought | 2 | Soil moisture deficit, crop water deficit, groundwater recharge |
| Groundwater depletion | 2 | GRACE gravity anomaly, aquifer compaction, extraction rates |
| Coastal erosion & sea level | 2 | Altimetry trend, shoreline change rate, mangrove loss |
| Permafrost | 2 | Active layer depth, thermokarst expansion, methane flux |
| Polar ice sheets | 1 | Greenland mass loss, outlet glacier discharge, melt runoff |
| Volcanic monitoring | 1 | InSAR ground uplift, magma depth, SO₂ flux |
| Air quality / desertification | 2 | AOD retrievals, dust mobilisation, albedo trend |

New documents can be added at runtime via `POST /index/text` or by extending `georag/seed.py`.

---

## Repository Structure

```
GeoRAG/
├── api.py                  FastAPI server — async job queue, CORS, input validation
├── main.py                 CLI for local dataset download, training, and indexing
├── render.yaml             Render deployment config (auto-deploy enabled)
├── requirements.txt        Production deps — BM25, FastAPI, OpenAI SDK (~5 MB RAM)
├── requirements-dev.txt    ML deps — torch, transformers, chromadb, sentence-transformers
├── runtime.txt             Python 3.11.0
│
├── georag/
│   ├── agent.py            GeoRAGAgent — BM25 retrieval + Llama 3.1 8B synthesis
│   ├── indexer.py          Dual-mode indexer: BM25 (default) or ChromaDB (GEORAG_FULL=true)
│   ├── seed.py             32 curated geospatial documents across 15 hazard domains
│   ├── models.py           GeoCLIP dual-encoder — ViT-Base + all-mpnet-base-v2
│   ├── train.py            Contrastive training — symmetric MNR loss, learnable temperature
│   └── data.py             BigEarthNet dataset downloader (HuggingFace streaming)
│
└── frontend/
    ├── app/
    │   ├── page.tsx        Query UI — submission, 2s polling, GeoReport renderer, 120s timeout
    │   ├── layout.tsx      Page metadata
    │   └── globals.css     Tailwind base + mono font
    ├── next.config.js      Security headers (X-Content-Type-Options, X-Frame-Options)
    └── vercel.json         Vercel deployment config
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 18+
- OpenRouter API key (free tier at [openrouter.ai](https://openrouter.ai))

### 1 — Clone and install

```bash
git clone https://github.com/AnshukmanMJ/georag_v2.git
cd georag_v2

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt       # production (BM25 only)
# pip install -r requirements-dev.txt # ML training mode
```

### 2 — Configure environment

```bash
cp .env.example .env
# Edit .env — add OPENROUTER_API_KEY
```

### 3 — Start the backend

```bash
uvicorn api:app --reload
# Starts on http://localhost:8000
# Auto-seeds 32 documents on first startup
```

### 4 — Start the frontend

```bash
cd frontend
cp .env.local.example .env.local
# Set NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run dev
# Opens on http://localhost:3000
```

---

## ML Training (optional)

Trains a GeoCLIP dual-encoder on BigEarthNet satellite image–text pairs, then builds a ChromaDB semantic index for cross-modal retrieval.

```bash
pip install -r requirements-dev.txt

python main.py --setup    # stream BigEarthNet from HuggingFace (~500 samples)
python main.py --train    # train GeoCLIP with symmetric MNR contrastive loss
python main.py --index    # embed corpus into ChromaDB with trained weights
```

Set `GEORAG_FULL=true` to activate ChromaDB + ONNX semantic search at runtime instead of BM25.

### GeoCLIP Architecture

| Component | Model | Output |
|---|---|---|
| Vision encoder | `google/vit-base-patch16-224` — CLS token | `ℝ⁷⁶⁸` |
| Text encoder | `sentence-transformers/all-mpnet-base-v2` — masked mean pool | `ℝ⁷⁶⁸` |
| Projection | Linear `W_v`, `W_t ∈ ℝ^{768×768}` | `ℝ⁷⁶⁸` |
| Normalisation | L₂ normalisation → unit hypersphere | cosine sim = dot product |
| Loss | Symmetric InfoNCE (MNR) with learnable log-temperature τ | — |

Training uses in-batch negatives: for a batch of N pairs, each image has N−1 text negatives from the same batch, and vice versa.

---

## API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check — `{"status": "ok"}` |
| `GET` | `/stats` | Index doc counts and readiness flag |
| `POST` | `/query` | Submit async query — returns `{"job_id": "..."}` |
| `GET` | `/query/{id}` | Poll job status — `running` / `completed` / `failed` |
| `GET` | `/search?q=...&n=8` | Raw BM25 search with scores |
| `POST` | `/index/text` | Index a new text document — `{"doc_id": "...", "text": "..."}` |
| `POST` | `/index/seed` | Force re-seed all 32 documents |

All write endpoints validate input size (10 MB file cap, 1000 char query cap, alphanumeric doc IDs). Jobs are stored in-memory — lost on process restart.

---

## Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes | — | OpenRouter API key |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS origins |
| `LLM_MODEL` | No | `google/meta-llama/llama-3.1-8b-instruct:free` | Override LLM model slug |
| `GEORAG_FULL` | No | `false` | Set `true` to use ChromaDB instead of BM25 |

---

## Deployment

### Backend — Render

`render.yaml` is configured for zero-config deploy:

```yaml
buildCommand: pip install -r requirements.txt   # ~5 MB, fits free tier RAM
startCommand: uvicorn api:app --host 0.0.0.0 --port $PORT
```

Set `OPENROUTER_API_KEY` in Render Environment Variables. GitHub auto-deploy is enabled — every push to `main` triggers a redeploy.

### Frontend — Vercel

`frontend/vercel.json` points `NEXT_PUBLIC_API_URL` to the Render backend. GitHub auto-deploy is enabled — every push to `main` triggers a Vercel build.

---

## License

MIT
