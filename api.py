import os
import uuid
import asyncio
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from georag.agent import GeoRAGAgent
from georag.indexer import GeoRAGIndexer
from georag.seed import seed_index

app = FastAPI(title="GeoRAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Shared state ─────────────────────────────────────────────────────────────

_executor = ThreadPoolExecutor(max_workers=4)
_jobs: dict[str, dict] = {}
_agent: Optional[GeoRAGAgent] = None


def get_agent() -> GeoRAGAgent:
    global _agent
    if _agent is None:
        _agent = GeoRAGAgent(
            model_path=os.environ.get("MODEL_PATH", "models/georag_model.pth"),
            persist_directory=os.environ.get("CHROMA_DIR", "./chroma_db"),
        )
    return _agent


@app.on_event("startup")
async def startup_event():
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, _auto_seed)


def _auto_seed():
    agent   = get_agent()
    seed_index(agent.indexer)


# ── Schemas ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    n_results: int = 5

class QueryResponse(BaseModel):
    job_id: str
    status: str

class JobResult(BaseModel):
    job_id: str
    status: str
    response: Optional[str] = None
    error: Optional[str] = None

class IndexTextRequest(BaseModel):
    doc_id: str
    text: str

# ── Helpers ──────────────────────────────────────────────────────────────────

def _run_query(job_id: str, query: str):
    try:
        agent    = get_agent()
        response = agent.run(query)
        _jobs[job_id] = {"status": "completed", "response": response, "error": None}
    except Exception as e:
        _jobs[job_id] = {"status": "failed", "response": None, "error": str(e)}

# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/stats")
def stats():
    agent     = get_agent()
    total     = agent.indexer.collection.count()
    results   = agent.indexer.collection.get(include=["metadatas"])
    types     = [m.get("type", "unknown") for m in (results["metadatas"] or [])]
    n_images  = types.count("image")
    n_texts   = types.count("text")
    return {
        "total_documents": total,
        "image_count": n_images,
        "text_count": n_texts,
        "index_ready": total > 0,
    }

@app.post("/query", response_model=QueryResponse)
async def submit_query(req: QueryRequest):
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {"status": "running", "response": None, "error": None}
    loop = asyncio.get_event_loop()
    loop.run_in_executor(_executor, _run_query, job_id, req.query)
    return QueryResponse(job_id=job_id, status="running")

@app.get("/query/{job_id}", response_model=JobResult)
def get_job(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResult(job_id=job_id, **job)

@app.post("/index/text")
async def index_text(req: IndexTextRequest):
    indexer = get_agent().indexer
    loop    = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, indexer.index_text, req.text, req.doc_id)
    return {"status": "indexed", "doc_id": req.doc_id}

@app.post("/index/image")
async def index_image(file: UploadFile = File(...)):
    import tempfile, shutil
    suffix   = os.path.splitext(file.filename)[1] or ".jpg"
    tmp_path = ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    indexer = get_agent().indexer
    loop    = asyncio.get_event_loop()
    await loop.run_in_executor(_executor, indexer.index_image, tmp_path)
    os.unlink(tmp_path)
    return {"status": "indexed", "filename": file.filename}

@app.post("/index/seed")
async def reseed():
    agent = get_agent()
    loop  = asyncio.get_event_loop()
    count = await loop.run_in_executor(_executor, lambda: seed_index(agent.indexer, force=True))
    return {"status": "seeded", "documents_added": count}

@app.get("/search")
async def search(q: str, n: int = 5):
    indexer = get_agent().indexer
    results = indexer.search(q, n_results=n)
    return results
