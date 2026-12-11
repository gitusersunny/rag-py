"""app/main.py — FastAPI application exposing the mini RAG pipeline.

Routes:
  GET  /                  — single-page frontend
  GET  /api/stats         — corpus statistics
  GET  /api/documents     — list documents
  POST /api/upload        — upload document (multipart file or JSON {name, content})
  POST /api/sample        — load the sample corpus
  DELETE /api/documents   — clear all documents
  GET  /api/documents/{id}  — document detail with chunks
  DELETE /api/documents/{id} — delete one document
  POST /api/query         — run the full RAG pipeline
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .rag.generation import generate
from .rag.store import get_store
from .sample_docs import SAMPLE_DOCS

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR.parent / "templates"

app = FastAPI(title="Mini RAG Pipeline", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(BASE_DIR.parent / "static")), name="static")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class PasteBody(BaseModel):
    name: Optional[str] = None
    content: str


class SampleBody(BaseModel):
    names: Optional[List[str]] = None


class QueryBody(BaseModel):
    question: str
    topK: int = 5


# ---------------------------------------------------------------------------
# Routes — frontend
# ---------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((TEMPLATE_DIR / "index.html").read_text("utf-8"))


# ---------------------------------------------------------------------------
# Routes — API
# ---------------------------------------------------------------------------
@app.get("/api/stats")
async def api_stats() -> dict:
    return {"ok": True, "stats": get_store().stats()}


@app.get("/api/documents")
async def api_list_documents() -> dict:
    docs = get_store().list_documents()
    return {
        "ok": True,
        "documents": [
            {
                "id": d.id,
                "name": d.name,
                "chunks": len(d.chunks),
                "totalTokens": d.total_tokens,
                "createdAt": d.created_at,
                "preview": d.content[:160],
                "charCount": len(d.content),
            }
            for d in docs
        ],
    }


@app.post("/api/upload")
async def api_upload(
    file: Optional[UploadFile] = File(None),
    name: Optional[str] = Form(None),
    content: Optional[str] = Form(None),
) -> JSONResponse:
    store = get_store()

    # Accept multipart (file or form fields) or JSON. FastAPI can't mix JSON
    # and multipart cleanly, so the frontend always sends multipart here.
    if file is not None and file.filename:
        raw = (await file.read()).decode("utf-8", errors="replace")
        doc_name = file.filename
    elif content is not None:
        raw = content
        doc_name = name or f"Pasted at {time.strftime('%H:%M:%S')}"
    else:
        # Fall back to JSON body if Content-Type was application/json.
        raise HTTPException(status_code=400, detail="Send a 'file' or form 'content'.")

    text = raw.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Document content is empty.")
    if len(text) > 200_000:
        raise HTTPException(status_code=413, detail="Document too large (max 200,000 characters).")

    doc = store.add_document(doc_name, text)
    return JSONResponse({
        "ok": True,
        "document": {
            "id": doc.id,
            "name": doc.name,
            "chunks": len(doc.chunks),
            "totalTokens": doc.total_tokens,
            "createdAt": doc.created_at,
            "preview": doc.content[:200],
        },
    })


@app.post("/api/upload/json")
async def api_upload_json(body: PasteBody) -> JSONResponse:
    """JSON upload endpoint for pasted text (no file)."""
    store = get_store()
    text = body.content.strip()
    if not text:
        raise HTTPException(status_code=400, detail="content is empty.")
    if len(text) > 200_000:
        raise HTTPException(status_code=413, detail="Document too large (max 200,000 characters).")
    name = body.name or f"Pasted at {time.strftime('%H:%M:%S')}"
    doc = store.add_document(name, text)
    return JSONResponse({
        "ok": True,
        "document": {
            "id": doc.id,
            "name": doc.name,
            "chunks": len(doc.chunks),
            "totalTokens": doc.total_tokens,
            "createdAt": doc.created_at,
            "preview": doc.content[:200],
        },
    })


@app.post("/api/sample")
async def api_load_sample(body: SampleBody) -> JSONResponse:
    store = get_store()
    wanted = set(body.names) if body.names else None
    loaded = []
    for sd in SAMPLE_DOCS:
        if wanted and sd.name not in wanted:
            continue
        doc = store.add_document(sd.name, sd.content)
        loaded.append({
            "id": doc.id,
            "name": doc.name,
            "chunks": len(doc.chunks),
            "totalTokens": doc.total_tokens,
        })
    return JSONResponse({"ok": True, "loaded": loaded})


@app.delete("/api/documents")
async def api_clear_all() -> JSONResponse:
    get_store().clear()
    return JSONResponse({"ok": True})


@app.get("/api/documents/{doc_id}")
async def api_get_document(doc_id: str) -> JSONResponse:
    store = get_store()
    doc = store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Not found")
    return JSONResponse({
        "ok": True,
        "document": {
            "id": doc.id,
            "name": doc.name,
            "content": doc.content,
            "chunks": [
                {
                    "id": c.id,
                    "index": c.index,
                    "text": c.text,
                    "start": c.start,
                    "end": c.end,
                    "tokenCount": c.token_count,
                    "vectorPreview": store.preview_vector(c.id),
                }
                for c in doc.chunks
            ],
            "totalTokens": doc.total_tokens,
            "createdAt": doc.created_at,
        },
    })


@app.delete("/api/documents/{doc_id}")
async def api_delete_document(doc_id: str) -> JSONResponse:
    ok = get_store().remove_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Not found")
    return JSONResponse({"ok": True})


@app.post("/api/query")
async def api_query(body: QueryBody) -> JSONResponse:
    store = get_store()
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required.")
    top_k = max(1, min(10, body.topK))

    t0 = time.perf_counter()
    retrieved = store.retrieve(question, top_k)
    t1 = time.perf_counter()

    if not retrieved:
        return JSONResponse({
            "ok": True,
            "question": question,
            "answer": "No documents are indexed yet. Upload a document or load the sample corpus, then ask again.",
            "sources": [],
            "citedSources": [],
            "timings": {"retrievalMs": int((t1 - t0) * 1000), "generationMs": 0, "totalMs": int((t1 - t0) * 1000)},
            "model": "none",
            "topK": top_k,
        })

    gen = generate(question, retrieved, top_k)
    t2 = time.perf_counter()

    return JSONResponse({
        "ok": True,
        "question": question,
        "answer": gen.answer,
        "citedSources": gen.cited_sources,
        "sources": [
            {
                "docId": r.chunk.doc_id,
                "docName": r.doc_name,
                "chunkId": r.chunk.id,
                "chunkIndex": r.chunk.index,
                "score": round(r.score, 4),
                "text": r.chunk.text,
                "start": r.chunk.start,
                "end": r.chunk.end,
                "vectorPreview": store.preview_vector(r.chunk.id),
            }
            for r in retrieved
        ],
        "timings": {
            "retrievalMs": int((t1 - t0) * 1000),
            "generationMs": gen.elapsed_ms,
            "totalMs": int((t2 - t0) * 1000),
        },
        "model": gen.model,
        "topK": top_k,
    })


@app.get("/api/health")
async def health() -> dict:
    return {"ok": True, "service": "mini-rag-pipeline", "lang": "python"}
