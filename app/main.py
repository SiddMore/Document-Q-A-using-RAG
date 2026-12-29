import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from app.rag import answer_question, delete_document, index_pdf, list_documents
from app.schemas import AskRequest, AskResponse, DocumentInfo, IngestResponse

app = FastAPI(title="Document Q&A RAG API", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(file: UploadFile) -> IngestResponse:
    safe_name = Path(file.filename or "upload.pdf").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path: Path | None = None
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        result = index_pdf(tmp_path, source_name=safe_name)
        return IngestResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink()


@app.get("/documents", response_model=list[DocumentInfo])
def get_documents() -> list[DocumentInfo]:
    return [DocumentInfo(**doc) for doc in list_documents()]


@app.delete("/documents/{filename}")
def remove_document(filename: str) -> dict[str, int | str]:
    deleted = delete_document(Path(filename).name)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"filename": filename, "chunks_deleted": deleted}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    try:
        result = answer_question(
            question=payload.question,
            top_k=payload.top_k,
            source_filter=payload.source_filter or None,
        )
        return AskResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc