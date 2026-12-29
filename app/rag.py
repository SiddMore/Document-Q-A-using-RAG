from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import settings

SYSTEM_PROMPT = """You are a grounded document Q&A assistant.
Answer the user's question using ONLY the provided context excerpts.
- Cite supporting excerpts inline as [source, p. page].
- If the context does not contain enough information to answer, state plainly that the uploaded documents do not cover this question. Do not guess or use outside knowledge."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
    ]
)


def _require_api_key() -> None:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Add it to your .env file.")


@lru_cache(maxsize=1)
def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    _require_api_key()
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        output_dimensionality=settings.embedding_dim,
    )


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    _require_api_key()
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        max_retries=2,
    )


def load_and_chunk_pdf(file_path: str | Path, source_name: str) -> tuple[int, list[Document]]:
    reader = PdfReader(str(file_path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("PDF is password-protected and cannot be indexed.")

    page_docs: list[Document] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            page_docs.append(
                Document(
                    page_content=text,
                    metadata={"source": source_name, "page": page_num},
                )
            )

    if not page_docs:
        raise ValueError(
            "No extractable text found in this PDF (image-only scans need OCR first)."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(page_docs)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    return len(page_docs), chunks


def index_pdf(file_path: str | Path, source_name: str) -> dict[str, Any]:
    pages_with_text, chunks = load_and_chunk_pdf(file_path, source_name)
    store = get_vector_store()

    # Replace any existing chunks for this filename so re-uploads never duplicate vectors
    existing = store.get(where={"source": source_name}, include=[])
    if existing["ids"]:
        store.delete(ids=existing["ids"])

    ids = [f"{source_name}::chunk_{i}" for i in range(len(chunks))]
    store.add_documents(documents=chunks, ids=ids)

    return {
        "filename": source_name,
        "pages_with_text": pages_with_text,
        "chunks_indexed": len(chunks),
    }


def list_documents() -> list[dict[str, Any]]:
    data = get_vector_store().get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        src = (meta or {}).get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return [{"filename": name, "chunks": count} for name, count in sorted(counts.items())]


def delete_document(source_name: str) -> int:
    store = get_vector_store()
    existing = store.get(where={"source": source_name}, include=[])
    ids = existing["ids"]
    if ids:
        store.delete(ids=ids)
    return len(ids)


def retrieve(
    question: str, top_k: int = 4, source_filter: str | None = None
) -> list[tuple[Document, float]]:
    metadata_filter = {"source": source_filter} if source_filter else None
    return get_vector_store().similarity_search_with_score(
        query=question,
        k=top_k,
        filter=metadata_filter,
    )


def answer_question(
    question: str, top_k: int = 4, source_filter: str | None = None
) -> dict[str, Any]:
    hits = retrieve(question, top_k=top_k, source_filter=source_filter)
    if not hits:
        return {
            "answer": "No indexed document chunks were found. Upload a PDF first.",
            "sources": [],
        }

    context_blocks = []
    sources = []
    for doc, distance in hits:
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        chunk_idx = doc.metadata.get("chunk_index", -1)
        context_blocks.append(f"[{src}, p. {page}]\n{doc.page_content}")
        sources.append(
            {
                "source": src,
                "page": int(page) if isinstance(page, int) else 0,
                "chunk_index": int(chunk_idx),
                "cosine_distance": round(float(distance), 4),
                "excerpt": doc.page_content[:400],
            }
        )

    messages = PROMPT.invoke(
        {"context": "\n\n---\n\n".join(context_blocks), "question": question}
    )
    response = get_llm().invoke(messages)

    return {
        "answer": response.text,
        "sources": sources,
    }