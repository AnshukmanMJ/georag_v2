import os
import uuid
import time
import asyncio
import tempfile
import shutil
import threading
from typing import Optional
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from georag.agent import GeoRAGAgent
from georag.seed import seed_index

# ── Config ────────────────────────────────────────────────────────────────────

_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",")]
_API_KEY         = os.environ.get("API_KEY", "")
_PUBLIC_PATHS    = {"/health", "/stats", "/docs", "/openapi.json"}
_MAX_QUERY_LEN   = 1000
_MAX_FILE_BYTES  = 10 * 1024 * 1024   # 10 MB
_ALLOWED_EXTS    = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_JOB_TTL_SECS    = 3600               # prune jobs older than 1 hour
_MAX_SEARCH_N    = 20

app = FastAPI(title="GeoRAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization", "X-Api-Key"],
)


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    if request.method == "OPTIONS":
        return await call_next(request)
    if _API_KEY and request.url.path not in _PUBLIC_PATHS:
        if request.headers.get("X-Api-Key") != _API_KEY:
            origin = request.headers.get("origin", "")
            allow  = origin if (origin in _ALLOWED_ORIGINS or "*" in _ALLOWED_ORIGINS) else ""
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
                headers={"Access-Control-Allow-Origin": allow or "*"},
            )
    return await call_next(request)

# ── Shared state ─────────────────────────────────────────────────────────────

_executor    = ThreadPoolExecutor(max_workers=4)
_jobs: dict[str, dict] = {}
_jobs_lock   = threading.Lock()
_agent: Optional[GeoRAGAgent] = None
_agent_lock  = threading.Lock()


def get_agent() -> GeoRAGAgent:
    global _agent
    if _agent is None:
        with _agent_lock:
            if _agent is None:
                _agent = GeoRAGAgent(
                    model_path=os.environ.get("MODEL_PATH", "models/georag_model.pth"),
                    persist_directory=os.environ.get("CHROMA_DIR", "./chroma_db"),
                )
    return _agent


def _prune_jobs():
    cutoff = time.time() - _JOB_TTL_SECS
    with _jobs_lock:
        expired = [k for k, v in _jobs.items() if v.get("created_at", 0) < cutoff]
        for k in expired:
            del _jobs[k]


@app.on_event("startup")
async def startup_event():
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_executor, _auto_seed)


def _auto_seed():
    try:
        agent = get_agent()
        seed_index(agent.indexer)
    except Exception as e:
        print(f"[startup] seed failed: {e}")


# ── Schemas ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=_MAX_QUERY_LEN)
    n_results: int = Field(5, ge=1, le=_MAX_SEARCH_N)

    @field_validator("query")
    @classmethod
    def strip_query(cls, v: str) -> str:
        return v.strip()

class QueryResponse(BaseModel):
    job_id: str
    status: str

class JobResult(BaseModel):
    job_id: str
    status: str
    response: Optional[str] = None
    error: Optional[str] = None

class IndexTextRequest(BaseModel):
    doc_id: str = Field(..., min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_\-]+$")
    text: str   = Field(..., min_length=1, max_length=10_000)

# ── Helpers ──────────────────────────────────────────────────────────────────

def _run_query(job_id: str, query: str):
    try:
        response = get_agent().run(query)
        with _jobs_lock:
            _jobs[job_id].update({"status": "completed", "response": response, "error": None})
    except Exception as e:
        with _jobs_lock:
            _jobs[job_id].update({"status": "failed", "response": None, "error": str(e)})


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/stats")
def stats():
    agent   = get_agent()
    total   = agent.indexer.count()
    types   = [m.get("type", "unknown") for m in agent.indexer.get_all_metadata()]
    return {
        "total_documents": total,
        "image_count":     types.count("image"),
        "text_count":      types.count("text"),
        "index_ready":     total > 0,
    }


@app.post("/query", response_model=QueryResponse)
async def submit_query(req: QueryRequest):
    _prune_jobs()
    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _jobs[job_id] = {
            "status": "running",
            "response": None,
            "error": None,
            "created_at": time.time(),
        }
    loop = asyncio.get_running_loop()
    loop.run_in_executor(_executor, _run_query, job_id, req.query)
    return QueryResponse(job_id=job_id, status="running")


@app.get("/query/{job_id}", response_model=JobResult)
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobResult(job_id=job_id, **{k: v for k, v in job.items() if k != "created_at"})


@app.post("/index/text")
async def index_text(req: IndexTextRequest):
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        _executor, get_agent().indexer.index_text, req.text, req.doc_id
    )
    return {"status": "indexed", "doc_id": req.doc_id}


@app.post("/index/image")
async def index_image(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in _ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"File type '{ext}' not allowed. Use: {_ALLOWED_EXTS}")

    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            chunk_size = 1024 * 64
            total = 0
            while chunk := await file.read(chunk_size):
                total += len(chunk)
                if total > _MAX_FILE_BYTES:
                    raise HTTPException(status_code=413, detail="File exceeds 10 MB limit")
                tmp.write(chunk)
            tmp_path = tmp.name

        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_executor, get_agent().indexer.index_image, tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return {"status": "indexed", "filename": file.filename}


@app.post("/index/seed")
async def reseed():
    loop  = asyncio.get_running_loop()
    count = await loop.run_in_executor(
        _executor, lambda: seed_index(get_agent().indexer, force=True)
    )
    return {"status": "seeded", "documents_added": count}


@app.get("/search")
async def search(q: str, n: int = 5):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    n = min(max(n, 1), _MAX_SEARCH_N)
    raw = get_agent().indexer.search(q.strip(), n_results=n)
    return {
        "ids":       raw.get("ids", [[]])[0],
        "documents": raw.get("documents", [[]])[0],
        "metadatas": raw.get("metadatas", [[]])[0],
        "distances": [round(float(d), 4) for d in (raw.get("distances", [[]])[0] or [])],
    }
