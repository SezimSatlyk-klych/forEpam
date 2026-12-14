"""The RAG pipeline: question -> embedding -> vector search -> prompt -> LLM answer."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from .retrieval import AdvancedRetriever, RetrievalOptions
from .store import SearchHit

SYSTEM_PROMPT = """You are ChessMentor, a friendly chess coach assistant of the Knight Fork Chess Club.

Rules:
- Answer using the CONTEXT documents provided in the user message. They come from the club's knowledge base.
- Cite the documents you used as [1], [2], ... matching their numbers in the CONTEXT.
- If the CONTEXT does not contain the answer, say "The knowledge base does not cover this." and then you may add
  general chess knowledge in a separate paragraph that starts with "General knowledge:".
- Never invent club rules, schedules or coach recommendations that are not in the CONTEXT.
- Use standard algebraic notation (1.e4 e5 2.Nf3) and keep answers concise and practical for the player's level."""

NO_RAG_SYSTEM_PROMPT = """You are ChessMentor, a friendly chess coach assistant. Answer concisely using standard algebraic notation."""


@dataclass
class RagAnswer:
    question: str
    answer: str
    hits: list[SearchHit]
    messages: list[dict] = field(default_factory=list)


def format_context(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no relevant documents were found in the knowledge base)"
    blocks = []
    for n, hit in enumerate(hits, start=1):
        blocks.append(f"[{n}] source: {hit.title} | {hit.category} | similarity {hit.score:.2f}\n{hit.content}")
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, hits: list[SearchHit], history: list[dict] | None = None, use_rag: bool = True) -> list[dict]:
    """Put the system prompt, short chat history, retrieved documents and the question in one context window."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT if use_rag else NO_RAG_SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    if use_rag:
        user_content = f"CONTEXT:\n{format_context(hits)}\n\nQUESTION:\n{question}"
    else:
        user_content = question
    messages.append({"role": "user", "content": user_content})
    return messages


class RagPipeline:
    def __init__(self, embedder, store, llm, top_k: int = 5, min_score: float = 0.3,
                 options: RetrievalOptions | None = None):
        self.retriever = AdvancedRetriever(embedder, store, options or RetrievalOptions(), llm)
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(self, question: str, history: list[dict] | None = None, category: str | None = None,
                 level: str | None = None, top_k: int | None = None, min_score: float | None = None) -> list[SearchHit]:
        return self.retriever.retrieve(
            question,
            history,
            top_k=top_k or self.top_k,
            category=category,
            level=level,
            min_score=self.min_score if min_score is None else min_score,
        )

    def prepare(self, question: str, history: list[dict] | None = None, use_rag: bool = True, **search) -> tuple[list[SearchHit], list[dict]]:
        hits = self.retrieve(question, history, **search) if use_rag else []
        return hits, build_messages(question, hits, history, use_rag)

    def answer(self, question: str, history: list[dict] | None = None, use_rag: bool = True, **search) -> RagAnswer:
        hits, messages = self.prepare(question, history, use_rag, **search)
        return RagAnswer(question, self.llm.chat(messages), hits, messages)

    def stream(self, question: str, history: list[dict] | None = None, use_rag: bool = True, **search) -> tuple[list[SearchHit], Iterator[str]]:
        hits, messages = self.prepare(question, history, use_rag, **search)
        return hits, self.llm.stream(messages)


def build_pipeline(settings=None, options: RetrievalOptions | None = None) -> RagPipeline:
    """Wire the real clients together from .env settings."""
    from .config import get_settings
    from .embeddings import EmbeddingClient
    from .llm import LLMClient
    from .store import VectorStore

    settings = settings or get_settings()
    store = VectorStore(settings.database_url, settings.embedding_dim)
    store.init_schema()
    return RagPipeline(EmbeddingClient(settings), store, LLMClient(settings), settings.top_k,
                       settings.min_score, options or settings.retrieval)
