"""Module 7: Streamlit interface.  Run with:  streamlit run app.py"""
import os

import streamlit as st
from dotenv import load_dotenv

from llm_client import GeminiLLM, LLMError
from rag_pipeline import RAGPipeline
from vector_store import Embedder

load_dotenv()
st.set_page_config(page_title="Domain RAG Chatbot", page_icon="📚", layout="wide")


def _api_key():
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:                                   # Streamlit Cloud: App settings -> Secrets
        return st.secrets.get("GEMINI_API_KEY")
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def get_embedder():
    return Embedder()


def get_pipeline() -> RAGPipeline:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RAGPipeline(embedder=get_embedder(), llm=GeminiLLM(api_key=_api_key()))
    return st.session_state.pipeline


def render_sources(sources):
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s.doc}**, page {s.page}  \n_similarity {s.score:.2f}_")
            st.caption(s.snippet + ("..." if len(s.snippet) >= 300 else ""))


st.session_state.setdefault("messages", [])
st.session_state.setdefault("uploader_key", 0)
pipeline = get_pipeline()

st.title("📚 Domain-Specific RAG Chatbot")
st.caption("Ask questions about your own PDFs. Answers come only from the uploaded documents.")

with st.sidebar:
    st.header("1. Documents")
    files = st.file_uploader("Upload PDF files (max 10 MB each)", type=["pdf"],
                             accept_multiple_files=True, key=f"up{st.session_state.uploader_key}")
    for f in files or []:
        st.write(f"📄 {f.name}")

    if st.button("Process Documents", type="primary", disabled=not files):
        with st.spinner("Reading, chunking and indexing..."):
            result = pipeline.add_documents([(f.name, f.getvalue()) for f in files])
        for name, info in result.indexed.items():
            st.success(f"{name}: {info['pages']} pages, {info['chunks']} chunks")
        for name, msg in result.errors.items():
            st.error(msg)

    if pipeline.store.doc_names:
        st.markdown("**Indexed documents**")
        for name in pipeline.store.doc_names:
            st.write(f"✅ {name}")
    if st.button("Clear documents"):
        pipeline.clear()
        st.session_state.messages = []
        st.session_state.uploader_key += 1
        st.rerun()

    st.header("2. Chat")
    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    with st.expander("Advanced settings"):
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 8, 4)
        min_score = st.slider("Relevance threshold", 0.0, 0.8, 0.25, 0.05,
                              help="Questions whose best match scores below this are refused.")
    if not _api_key():
        st.warning("GEMINI_API_KEY not found. Add it to .env (local) or Secrets (Streamlit Cloud).")
    st.info("Your PDFs are processed in memory and are not saved. Do not upload confidential "
            "documents without permission.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

if pipeline.is_empty():
    st.info("👈 Upload PDFs in the sidebar and click **Process Documents** to start.")

question = st.chat_input("Ask a question about your documents", disabled=pipeline.is_empty())
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents and generating answer..."):
                answer = pipeline.ask(question, top_k=top_k, min_score=min_score)
            st.markdown(answer.text)
            if answer.sources:
                render_sources(answer.sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer.text, "sources": answer.sources})
        except LLMError as exc:
            st.error(str(exc))
            st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {exc}"})  # keep it visible

st.caption("⚠️ AI answers can be wrong. Please verify important or high-stakes information in the source document.")
