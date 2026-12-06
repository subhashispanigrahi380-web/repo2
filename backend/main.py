"""FastAPI application serving the Healthcare RAG API, Evals, and Frontend."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import settings
from backend.evals import (
    clear_live_evals,
    load_eval_dataset,
    load_live_evals,
    record_live_eval,
    run_eval_suite,
)
from backend.rag import HealthcareRAG

rag_engine: HealthcareRAG | None = None


def get_rag() -> HealthcareRAG:
    """Return the active HealthcareRAG instance, initializing lazily if needed."""
    global rag_engine
    if rag_engine is None:
        rag_engine = HealthcareRAG()
    return rag_engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_rag()
    yield


app = FastAPI(
    title="CareLens Healthcare RAG & Evals",
    description="Simple clinical decision-support RAG powered by Python, FastAPI, and Gemini.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    strict_kb: bool = False
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class EvalRunRequest(BaseModel):
    mode: Literal["fast", "full"] = "full"
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/api/health")
def health() -> dict[str, Any]:
    rag = get_rag()
    return {
        "status": "ok",
        "api_key_configured": bool(rag.api_key),
        "model": rag.model_name,
        "embed_model": rag.embed_model,
        "retrieval_mode": rag.retrieval_mode,
        "documents_count": len(rag.documents),
        "chunks_count": len(rag.chunks),
        "embedding_error": rag.last_embedding_error,
    }


@app.get("/api/documents")
def list_documents() -> dict[str, Any]:
    rag = get_rag()
    return {
        "documents": rag.documents,
        "total_chunks": len(rag.chunks),
        "retrieval_mode": rag.retrieval_mode,
    }


@app.get("/api/documents/{doc_id}")
def get_document_chunks(doc_id: str) -> dict[str, Any]:
    rag = get_rag()
    chunks = [
        {
            "chunk_id": c.chunk_id,
            "section": c.section,
            "text": c.text,
            "char_count": c.char_count,
        }
        for c in rag.chunks
        if c.doc_id == doc_id
    ]
    if not chunks:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"doc_id": doc_id, "chunks": chunks}


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    raw_name = Path(file.filename).name
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
    suffix = Path(safe_name).suffix.lower()
    if suffix not in {".md", ".txt", ".pdf"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .md, .txt, or .pdf files only.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 5 MB limit.")

    target_path = settings.upload_dir / safe_name
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_bytes(content)

    rag = get_rag()
    stats = rag.rebuild_index()
    return {"uploaded": safe_name, "index": stats}


@app.post("/api/ask")
def ask_question(payload: AskRequest) -> dict[str, Any]:
    rag = get_rag()
    if not rag.api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured.")
    try:
        history_dicts = [t.model_dump() for t in payload.history]
        result = rag.ask(
            payload.question.strip(),
            top_k=payload.top_k,
            strict_kb=payload.strict_kb,
            history=history_dicts,
        )
        result["live_eval"] = record_live_eval(result)
        return result
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Gemini RAG error: {exc}") from exc


@app.get("/api/evals/live")
def get_live_evals() -> dict[str, Any]:
    return load_live_evals()


@app.delete("/api/evals/live")
def reset_live_evals() -> dict[str, str]:
    clear_live_evals()
    return {"status": "cleared"}


@app.get("/api/evals/dataset")
def get_eval_dataset() -> dict[str, Any]:
    cases = load_eval_dataset()
    return {"cases": cases, "count": len(cases)}


@app.get("/api/evals/latest")
def get_latest_eval_report() -> dict[str, Any]:
    if not settings.eval_report_path.exists():
        return {"report": None}
    return {"report": json.loads(settings.eval_report_path.read_text(encoding="utf-8"))}


@app.post("/api/evals/run")
def trigger_eval_run(payload: EvalRunRequest) -> dict[str, Any]:
    rag = get_rag()
    if payload.mode == "full" and not rag.api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY required for full eval mode.")
    try:
        report = run_eval_suite(rag, top_k=payload.top_k, mode=payload.mode, save_report=True)
        return {"report": report}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Eval run failed: {exc}") from exc


if settings.frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.frontend_dir)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = settings.frontend_dir / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="127.0.0.1", port=settings.port, reload=False)
