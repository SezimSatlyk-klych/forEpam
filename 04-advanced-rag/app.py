"""Streamlit web UI for ChessMentor.  Run:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from chessrag.config import get_settings
from chessrag.documents import CATEGORIES, LEVELS
from chessrag.rag import build_pipeline
from chessrag.retrieval import RetrievalOptions

st.set_page_config(page_title="ChessMentor RAG", page_icon="♟️", layout="wide")


@st.cache_resource(show_spinner="Connecting to the vector DB and LLM...")
def get_pipeline(advanced: bool = True):
    return build_pipeline(options=RetrievalOptions.advanced() if advanced else RetrievalOptions())


settings = get_settings()
try:
    pipeline = get_pipeline()
except Exception as exc:  # show setup problems in the UI instead of a stack trace
    st.error(f"Setup problem: {exc}")
    st.info("Check `.env`, start the DB with `docker compose up -d` and run `python -m chessrag.ingest`.")
    st.stop()

# ---------- sidebar ----------
with st.sidebar:
    st.title("♞ ChessMentor")
    st.caption("A RAG chess coach for the Knight Fork Chess Club")
    use_rag = st.toggle("Use knowledge base (RAG)", value=True,
                        help="Turn off to compare with the plain LLM answer")
    advanced = st.toggle("Advanced retrieval (Module 4)", value=True,
                         help="Notation lookup, follow-up handling, BM25 and reranking. Off = plain vector search from Module 3")
    pipeline = get_pipeline(advanced)
    category = st.selectbox("Category filter", ["all", *sorted(CATEGORIES)])
    level = st.selectbox("Level filter", ["all", *sorted(LEVELS)])
    top_k = st.slider("Documents to retrieve (top-k)", 1, 10, settings.top_k)
    min_score = st.slider("Minimum similarity", 0.0, 1.0, settings.min_score, 0.05)

    st.divider()
    stats = pipeline.store.stats()
    st.metric("Documents", stats["documents"])
    st.metric("Chunks (vectors)", stats["chunks"])
    st.caption(" · ".join(f"{k}: {v}" for k, v in stats["by_category"].items()))
    st.caption(f"LLM: `{settings.provider}:{settings.chat_model}`  \n"
               f"Embeddings: `{settings.embedding_model}` ({settings.embedding_dim} d)")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("**Try asking:**")
    examples = [
        "What opening should a beginner in our club play as White?",
        "How do I win the Lucena position?",
        "What is the Fried Liver Attack and how does Black avoid it?",
        "My game on Lichess was labelled C42. Which beginner mistake should I avoid as Black?",
        "Explain the plans in the Mar del Plata King's Indian.",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex

# ---------- chat ----------
st.header("Ask your chess coach")
st.session_state.setdefault("messages", [])


def render_sources(hits) -> None:
    if not hits:
        st.caption("No documents above the similarity threshold.")
        return
    with st.expander(f"Sources ({len(hits)} chunks retrieved)"):
        for n, h in enumerate(hits, start=1):
            st.markdown(f"**[{n}] {h.title}** — `{h.category}` · `{h.level}` · similarity **{h.score:.3f}**")
            st.code(h.content, language=None, wrap_lines=True)


for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="♟️" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("rag"):
            render_sources(msg["hits"])
        elif msg["role"] == "assistant":
            st.caption("Plain LLM answer (RAG off)")

question = st.chat_input("Ask about openings, tactics, endgames or club training...")
question = question or st.session_state.pop("pending", None)

if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="♟️"):
        try:
            with st.spinner("Searching the knowledge base..."):
                hits, tokens = pipeline.stream(
                    question, history, use_rag=use_rag,
                    category=None if category == "all" else category,
                    level=None if level == "all" else level,
                    top_k=top_k, min_score=min_score,
                )
            answer = st.write_stream(tokens)
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.stop()
        if use_rag:
            render_sources(hits)
        else:
            st.caption("Plain LLM answer (RAG off)")

    st.session_state.messages.append({"role": "assistant", "content": answer, "hits": hits, "rag": use_rag})
