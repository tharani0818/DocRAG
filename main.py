import json
import os
import re
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from rag.extract import TEMPLATES, answer, answer_stream, extract_document
from rag.index import HybridIndex
from rag.ingest import SUPPORTED, ingest
from rag.router import choose_alpha

DATA = Path(os.getenv("DATA_DIR", "data"))
MAX_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "25")) * 1024 * 1024)
(DATA / "uploads").mkdir(parents=True, exist_ok=True)
index = HybridIndex(str(DATA / "index"))
app = FastAPI(title="DocRAG")


class SearchReq(BaseModel):
    query: str
    k: int = 8
    alpha: float | None = 0.5  # null = adaptive: chosen from the query itself
    doc: str | None = None


class AskReq(SearchReq):
    history: list[dict] = []


class ExtractReq(BaseModel):
    doc: str
    fields: list[str] = []
    template: str = "general"


def safe_name(name: str) -> str:
    return re.sub(r"[^\w.\- ]", "_", Path(name or "").name).strip(". ")[:150]


@app.get("/health")
def health():
    return {"ok": True, "documents": len(index.documents()), "vector_db": index.store.kind}


@app.get("/api/templates")
def templates():
    return TEMPLATES


@app.get("/api/documents")
def documents():
    return index.documents()


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = safe_name(file.filename)
    ext = Path(name).suffix.lower()
    if not name or ext not in SUPPORTED:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(SUPPORTED))}")
    dest, size = DATA / "uploads" / name, 0
    with dest.open("wb") as f:
        while block := await file.read(1024 * 1024):
            size += len(block)
            if size > MAX_BYTES:
                f.close(); dest.unlink(missing_ok=True)
                raise HTTPException(413, f"File exceeds {MAX_BYTES // (1024 * 1024)} MB limit.")
            f.write(block)
    try:
        chunks = ingest(dest, name)
        if not chunks:
            raise ValueError("No extractable text found (scanned PDF? run OCR first, e.g. ocrmypdf).")
        index.remove(name)  # re-upload replaces
        index.add(chunks)
    except Exception as e:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    return {"name": name, "chunks": len(chunks)}


@app.delete("/api/documents/{name}")
def delete(name: str):
    name = safe_name(name)
    index.remove(name)
    (DATA / "uploads" / name).unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/search")
def search(r: SearchReq):
    alpha, why = (r.alpha, "fixed by the caller") if r.alpha is not None else choose_alpha(r.query)
    hits = index.search(r.query, r.k, alpha, r.doc)
    for h in hits:  # hits are fresh dicts, safe to annotate
        h["alpha"], h["alpha_reason"] = alpha, why
    return hits


class NovelReq(BaseModel):
    query: str
    doc: str | None = None
    k: int = 5
    history: list[dict] = []


@app.post("/api/novelties/query")
def novelties_query(r: NovelReq):
    """Run the three novelties for the USER'S question on the user's own indexed documents (read-only).
    Different question or different documents -> different output."""
    from evaluation.report import build_query_report
    try:
        return build_query_report(index, r.query, r.doc, r.k, r.history)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/route")
def route(q: str):
    """Show which alpha the adaptive router would pick for a query, and why."""
    alpha, why = choose_alpha(q)
    return {"query": q, "alpha": alpha, "reason": why}


@app.post("/api/extract")
def extract(r: ExtractReq):
    if r.doc not in {d["name"] for d in index.documents()}:
        raise HTTPException(404, "Document not found")
    if r.template not in TEMPLATES:
        raise HTTPException(400, "Unknown template")
    return extract_document(index, r.doc, r.fields, r.template).model_dump()


@app.post("/api/ask")
def ask(r: AskReq):
    return answer(index, r.query, r.doc, r.alpha, r.history)


@app.post("/api/ask/stream")
def ask_stream(r: AskReq):
    def gen():
        try:
            for ev, data in answer_stream(index, r.query, r.doc, r.alpha, r.history):
                yield f"event: {ev}\ndata: {json.dumps(data)}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'message': str(e)})}\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.get("/")
def home():
    # never cache the page, so an updated index.html is always picked up
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory="static"), name="static")
