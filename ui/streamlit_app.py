import os
from urllib.parse import quote

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Document Q&A (RAG)", layout="wide")
st.title("Document Q&A Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []


def fetch_documents() -> tuple[list[dict], str | None]:
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=10)
        resp.raise_for_status()
        return resp.json(), None
    except requests.RequestException as exc:
        return [], str(exc)


with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button("Index PDF", disabled=uploaded is None, width="stretch") and uploaded is not None:
        with st.status("Chunking & embedding...", expanded=False):
            try:
                files = {
                    "file": (uploaded.name, uploaded.getvalue(), "application/pdf")
                }
                resp = requests.post(f"{API_URL}/ingest", files=files, timeout=180)
                resp.raise_for_status()
                info = resp.json()
                st.success(
                    f"Indexed {info['filename']} ({info['chunks_indexed']} chunks across {info['pages_with_text']} pages)."
                )
            except requests.RequestException as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                st.error(f"Indexing failed: {detail}")

    docs, api_error = fetch_documents()
    doc_names = [d["filename"] for d in docs]

    if api_error:
        st.warning(
            f"Cannot reach FastAPI at {API_URL}. Make sure uvicorn is running."
        )
    elif docs:
        st.subheader("Indexed files")
        for doc in docs:
            col1, col2 = st.columns([4, 1])
            col1.caption(f"{doc['filename']} ({doc['chunks']} chunks)")
            if col2.button(
                "✕", key=f"del_{doc['filename']}", help="Delete document"
            ):
                try:
                    del_resp = requests.delete(
                        f"{API_URL}/documents/{quote(doc['filename'], safe='')}",
                        timeout=15,
                    )
                    del_resp.raise_for_status()
                    st.rerun()
                except requests.RequestException as exc:
                    detail = (
                        exc.response.text if exc.response is not None else str(exc)
                    )
                    st.error(f"Delete failed: {detail}")
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=4)
    selected = st.selectbox(
        "Filter by document", options=["All documents", *doc_names]
    )
    source_filter = None if selected == "All documents" else selected

    if st.button("Clear chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Retrieved sources"):
                for s in msg["sources"]:
                    st.markdown(
                        f"**{s['source']} — p. {s['page']}** (cosine distance: `{s['cosine_distance']}`)"
                    )
                    st.caption(s["excerpt"])

if prompt := st.chat_input("Ask a question about your uploaded PDFs..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating answer..."):
            try:
                resp = requests.post(
                    f"{API_URL}/ask",
                    json={
                        "question": prompt,
                        "top_k": top_k,
                        "source_filter": source_filter,
                    },
                    timeout=90,
                )
                resp.raise_for_status()
                data = resp.json()
                answer = data["answer"]
                sources = data["sources"]
            except requests.RequestException as exc:
                detail = exc.response.text if exc.response is not None else str(exc)
                answer = f"API error: {detail}"
                sources = []

        st.markdown(answer)
        if sources:
            with st.expander("Retrieved sources"):
                for s in sources:
                    st.markdown(
                        f"**{s['source']} — p. {s['page']}** (cosine distance: `{s['cosine_distance']}`)"
                    )
                    st.caption(s["excerpt"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )