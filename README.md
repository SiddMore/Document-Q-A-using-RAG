# Document Q&A Assistant (RAG)

A containerized Retrieval-Augmented Generation (RAG) application that parses PDF documents, stores embeddings in ChromaDB, retrieves top matching chunks using cosine distance, and grounds Gemini API answers with inline `[source, p. page]` citations.

## Architecture

**PDF Upload (Streamlit UI)**
        │
        ▼
**FastAPI Backend (/ingest, /documents, /ask, /health)**
        │
        ├── Ingestion: pypdf → RecursiveCharacterTextSplitter → gemini-embedding-2 (768-dim) → ChromaDB (cosine)
        │
        └── Query:     Embed question → Top-k ChromaDB retrieval → gemini-3.5-flash-lite → Cited answer + sources


## Tech Stack

- **LLM & Embeddings:** Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-2`) via `langchain-google-genai`
- **RAG & Parsing:** `langchain-core`, `langchain-text-splitters`, `pypdf` (no `langchain-community`)
- **Vector Store:** ChromaDB (`langchain-chroma`, cosine distance, persistent local volume)
- **Backend & UI:** FastAPI, Uvicorn, Pydantic, Streamlit
- **Containerization:** Docker & Docker Compose (`python:3.12-slim`)

## Project Structure

**doc-qa-rag/**
**├── app/**
│   ├── __init__.py
│   ├── config.py             # Environment settings loader
│   ├── rag.py                # PDF chunking, ChromaDB indexing, retrieval, grounded QA
│   ├── schemas.py            # Pydantic request/response models
│   └── main.py               # FastAPI endpoints
**├── ui/**
│   └── streamlit_app.py      # Chat UI, PDF upload, document filter, source inspector
**├── eval/**
│   ├── test_questions.json   # 15-question eval set (single-doc, cross-doc, out-of-context)
│   └── evaluate.py           # Hit Rate@k, MRR@k, keyword recall, refusal check
**├── sample_docs/**              # Non-confidential sample PDFs for reproducing benchmarks
│   ├── EarthAtmosphereOverview.pdf
│   ├── SolarSystemOverview.pdf
│   └── WaterCycleOverview.pdf
├── **Dockerfile**
├── **docker-compose.yml**
├── **requirements.txt**
└── **.env.example**


**## Quick Start (Docker Compose)**

**1. Clone the repository and create '.env':**
        powershell
   # PowerShell (Windows)
   Copy-Item .env.example .env
   
        bash
   # Bash (macOS / Linux / WSL)
   cp .env.example .env
   
   Add your Google AI Studio key to 'GOOGLE_API_KEY' in '.env'.

**2. Build and launch both services:**
        bash
   docker compose up --build
  
   - FastAPI Swagger docs: `http://localhost:8000/docs`
   - Streamlit chat UI: `http://localhost:8501`

**3. Upload the sample PDFs and run the evaluation (optional):**
   Upload all three PDFs from `sample_docs/` via the Streamlit sidebar at `http://localhost:8501` (or `POST /ingest`), then run:
        bash
   docker compose exec api python -m eval.evaluate --k 4
   

## Local Development (Without Docker)

    powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload       # Terminal 1
streamlit run ui/streamlit_app.py   # Terminal 2
python -m eval.evaluate --k 4       # Terminal 3


## API Endpoints

| Method       | Path                    | Description                                                                                       |
|--------------|-------------------------|---------------------------------------------------------------------------------------------------|
| `GET`        | `/health`               | Service health check                                                                              |
| `POST`       | `/ingest`               | Upload, chunk, embed, and index a PDF (replaces existing chunks for the same filename)            |
| `GET`        | `/documents`            | List indexed PDFs and chunk counts                                                                |
| `DELETE`     | `/documents/{filename}` | Delete all stored chunks for a document                                                           |
| `POST`       | `/ask`                  | Ask a question with `top_k` and optional `source_filter`; returns cited answer + retrieved chunks |

## Retrieval Benchmark

Evaluated on the 3 non-confidential sample PDFs included in `sample_docs/` (`SolarSystemOverview.pdf`, `EarthAtmosphereOverview.pdf`, `WaterCycleOverview.pdf`) using `eval/test_questions.json` (15 questions: 9 single-document, 3 cross-document, and 3 out-of-context refusal checks).

| Metric                          | `1000/200` @ `k=4` | `1000/200` @ `k=2` | `500/100` @ `k=4` | `500/100` @ `k=2` |
|---------------------------------|--------------------|--------------------|-------------------|-------------------|
| Single-Doc Hit Rate@k           | **9/9 (100.0%)**   | **9/9 (100.0%)**   | **9/9 (100.0%)**  | 8/9 (88.9%)       |
| Single-Doc MRR@k                | **0.833**          | **0.833**          | 0.806             | 0.778             |
| Single-Doc Keyword Recall@k     | **9/9 (100.0%)**   | **9/9 (100.0%)**   | **9/9 (100.0%)**  | 8/9 (88.9%)       |
| Cross-Doc All-Source@k          | 2/3 (66.7%)        | 1/3 (33.3%)        | **3/3 (100.0%)**  | 0/3 (0.0%)        |
| Cross-Doc Source Recall@k       | 5/6 (83.3%)        | 4/6 (66.7%)        | **6/6 (100.0%)**  | 3/6 (50.0%)       |
| Cross-Doc Keyword Recall@k      | **6/6 (100.0%)**   | 4/6 (66.7%)        | 5/6 (83.3%)       | 2/6 (33.3%)       |
| Overall Keyword Recall@k        | **15/15 (100.0%)** | 13/15 (86.7%)      | 14/15 (93.3%)     | 10/15 (66.7%)     |
| Avg Top-1 Cosine (in-context)   | 0.2818             | 0.2818             | **0.2453**        | **0.2453**        |
| Avg Top-1 Cosine (OOC) | 0.4507 | 0.4507             | 0.4404             | 0.4404            |                   |
| In-context vs. OOC distance gap | 0.1689             | 0.1689             | **0.1951**        | **0.1951**        |
| OOC Refusal Heuristic | **3/3** |         —          |         —          |          —        |         —         |

**Selected configuration:** `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `top_k=4` (highest MRR and overall keyword recall, plus graceful degradation at `k=2`). Smaller `500/100` chunks sharpened top-1 cosine distance (`0.2453` vs. `0.2818`) and cross-document source coverage at `k=4`, but dropped sharply on cross-document queries at `k=2`.

### Reproducing the Benchmark

> **Note:** The three PDFs inside `sample_docs/` are the exact files used for the results above. Keep their original filenames intact when uploading, because `eval/test_questions.json` matches `expected_source` case-sensitively.

1. Start the app (`docker compose up --build`, or run `uvicorn` locally) and upload all three PDFs from `sample_docs/` via the Streamlit sidebar at `http://localhost:8501` — or via the API:
   ```powershell
   # PowerShell (Windows) — use curl on Bash / macOS / Linux
   curl.exe -X POST "http://localhost:8000/ingest" -F "file=@sample_docs/EarthAtmosphereOverview.pdf"
   curl.exe -X POST "http://localhost:8000/ingest" -F "file=@sample_docs/SolarSystemOverview.pdf"
   curl.exe -X POST "http://localhost:8000/ingest" -F "file=@sample_docs/WaterCycleOverview.pdf"
   ```
2. Run the evaluation script (use `--check-refusals` to also verify the 3 out-of-context Gemini refusals):
   ```bash
   docker compose exec api python -m eval.evaluate --k 4
   docker compose exec api python -m eval.evaluate --k 2
   docker compose exec api python -m eval.evaluate --k 4 --check-refusals
   ```
   *(If running locally without Docker, run `python -m eval.evaluate --k 4` from the project root.)*
3. To compare `500/100` vs. `1000/200`, stop the server/containers, update `CHUNK_SIZE` and `CHUNK_OVERLAP` in `.env`, delete `chroma_db/`, restart, re-upload the 3 PDFs from `sample_docs/`, and re-run the commands above.

## Limitations & Privacy Note

- **Text-based PDFs only:** Image-only scanned PDFs require OCR before indexing.
- **Local single-user setup:** Currently configured with one shared ChromaDB collection (`pdf_docs`) and local persistence for running and benchmarking locally. If adapted for public multi-user deployment later, per-session collection isolation and user-supplied API key handling (plus ephemeral storage notices) can be added then.
- **Free Tier privacy:** Do not upload confidential documents when using a Gemini API Free Tier key.