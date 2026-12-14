"""Advanced retrieval: lexical search, chess-aware lookup, follow-up handling and fusion.

Every technique is a separate switch (see `RetrievalOptions`), so the evaluation can measure each one alone
and the original Module 3 behaviour is simply "all switches off".
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .store import SearchHit, VectorStore

Key = tuple[str, int]  # (doc_id, chunk_index)


@dataclass(frozen=True)
class RetrievalOptions:
    hybrid: bool = False         # BM25 + vector search, merged with reciprocal rank fusion
    notation: bool = False       # ECO codes and move orders are resolved against document metadata
    followup: str = "off"        # off | previous | llm: how a question that depends on the chat is completed
    rerank: bool = False         # a cross-encoder re-reads the candidates together with the question
    candidates: int = 20         # how many chunks each channel contributes to the fusion

    @classmethod
    def advanced(cls) -> "RetrievalOptions":
        return cls(hybrid=True, notation=True, followup="previous", rerank=True)


# ---------- lexical channel ----------
STOPWORDS = set("""a an and any are as at be been but by can do does for from has have how i if in into is it its me my of on or
our she he so than that the their them then there they this to was we what when where which who why will with would you your""".split())
_MOVE_NUMBER = re.compile(r"\b\d+\.(?:\.\.)?\s*(?=[a-hKQRBNO])")
_TOKEN = re.compile(r"[a-z0-9]+(?:[-+'][a-z0-9]+)*", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Words and chess moves. Move numbers are removed, so "3...Nxe4" in a question matches "Nxe4" in a text."""
    tokens = []
    for token in _TOKEN.findall(_MOVE_NUMBER.sub(" ", text).lower().replace("'s", "")):
        if token in STOPWORDS:
            continue
        if len(token) > 3 and token.isalpha() and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25Index:
    """Small in-memory BM25 (Okapi). The whole knowledge base is below 100 chunks, so no extra service is needed."""

    def __init__(self, chunks: dict[Key, str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = {key: Counter(tokenize(text)) for key, text in chunks.items()}
        self.length = {key: sum(tf.values()) for key, tf in self.tf.items()}
        self.avg_length = sum(self.length.values()) / max(len(self.length), 1)
        self.df = Counter(term for tf in self.tf.values() for term in tf)

    def search(self, query: str, top_k: int) -> list[Key]:
        scores: dict[Key, float] = {}
        for term in set(tokenize(query)):
            if term not in self.df:
                continue
            idf = math.log(1 + (len(self.tf) - self.df[term] + 0.5) / (self.df[term] + 0.5))
            for key, tf in self.tf.items():
                if f := tf[term]:
                    norm = f + self.k1 * (1 - self.b + self.b * self.length[key] / self.avg_length)
                    scores[key] = scores.get(key, 0.0) + idf * f * (self.k1 + 1) / norm
        return sorted(scores, key=lambda k: -scores[k])[:top_k]


def reciprocal_rank_fusion(rankings: list[list[Key]], k: int = 60) -> list[Key]:
    scores: dict[Key, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda key: -scores[key])


# ---------- chess notation channel ----------
_ECO = re.compile(r"\b([A-E])(\d\d)\b")
_ECO_RANGE = re.compile(r"\b([A-E])(\d\d)(?:-([A-E])(\d\d))?\b")
_SAN = re.compile(r"(?:O-O-O|O-O|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8])(?:=[QRBN])?")


def _eco_number(letter: str, digits: str) -> int:
    return (ord(letter) - ord("A")) * 100 + int(digits)


def eco_ranges(eco: str) -> list[tuple[int, int]]:
    """'C50-C54' -> [(250, 254)];  'D02, A46' -> [(302, 302), (46, 46)]"""
    return [(_eco_number(a, b), _eco_number(c or a, d or b)) for a, b, c, d in _ECO_RANGE.findall(eco)]


def opening_moves(text: str) -> list[str]:
    """Moves of a line that starts from move 1: 'after 1.e4 e5 2.Nf3?' -> ['e4', 'e5', 'Nf3']"""
    start = re.search(r"\b1\.\s*(?!\.)", text)
    return _SAN.findall(text[start.end():].split("(")[0]) if start else []


class NotationIndex:
    """Maps ECO codes and move orders to documents through the `eco` and `moves` annotations."""

    def __init__(self, openings: dict[str, tuple[str | None, str | None]]):
        self.eco = {doc_id: eco_ranges(eco) for doc_id, (eco, _) in openings.items() if eco}
        self.lines = {doc_id: opening_moves(moves) for doc_id, (_, moves) in openings.items() if moves}

    def lookup(self, question: str) -> str | None:
        """The most specific opening named by notation, or None when the question has no usable notation."""
        moves = opening_moves(question)
        # the document's whole line must be a prefix of the question's line; the longest (most specific) line wins
        matches = [(len(line), doc_id) for doc_id, line in self.lines.items() if len(line) >= 2 and moves[: len(line)] == line]
        if matches:
            return max(matches)[1]
        for code in (_eco_number(*m) for m in _ECO.findall(question)):
            found = [(high - low, doc_id) for doc_id, rs in self.eco.items() for low, high in rs if low <= code <= high]
            if found:
                return min(found)[1]  # the narrowest range is the most specific opening
        return None


# ---------- follow-up questions ----------
_REFERENCE = re.compile(r"\b(it|its|that|this|these|those|them|they|there|one|he|she|each|same|other)\b|^(and|but|so|what about|how about|why)\b",
                        re.IGNORECASE)

REWRITE_PROMPT = """Rewrite the LAST QUESTION as one standalone question for a chess knowledge base search.
Replace words like "it", "that", "there" with what they refer to in the conversation.
If the last question is already clear without the conversation, return it unchanged.
Return only the question, nothing else."""


def needs_context(question: str) -> bool:
    """Does the question point back at the conversation (pronoun, 'And ...?'), or is it too short to stand alone?"""
    return bool(_REFERENCE.search(question.strip())) or len(tokenize(question)) <= 3


def standalone_question(question: str, history: list[dict] | None, mode: str, llm=None) -> str:
    previous = [turn["content"] for turn in history or [] if turn["role"] == "user"]
    if mode == "off" or not previous:
        return question
    if mode == "previous":
        return f"{previous[-1]} {question}" if needs_context(question) else question
    if mode == "llm":
        talk = "\n".join(f"{t['role']}: {t['content'][:400]}" for t in history[-4:])
        rewritten = llm.chat([{"role": "system", "content": REWRITE_PROMPT},
                              {"role": "user", "content": f"CONVERSATION:\n{talk}\n\nLAST QUESTION:\n{question}"}])
        return rewritten.strip().strip('"') or question
    raise ValueError(f"unknown follow-up mode {mode!r}")


# ---------- reranking ----------
class CrossEncoderReranker:
    """MS MARCO MiniLM cross-encoder on ONNX Runtime (CPU). ~80 MB, downloaded on first use."""

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2"):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model)

    def order(self, query: str, texts: list[str]) -> list[int]:
        scores = list(self._model.rerank(query, texts))
        return sorted(range(len(texts)), key=lambda i: -scores[i])


# ---------- everything together ----------
class AdvancedRetriever:
    def __init__(self, embedder, store: VectorStore, options: RetrievalOptions, llm=None, reranker=None):
        self.embedder, self.store, self.options, self.llm = embedder, store, options, llm
        self._bm25 = BM25Index(store.all_chunks()) if options.hybrid else None
        self._notation = NotationIndex(store.openings()) if options.notation else None
        self._reranker = (reranker or CrossEncoderReranker()) if options.rerank else None

    def retrieve(self, question: str, history: list[dict] | None = None, *, top_k: int = 5, min_score: float = 0.0,
                 category: str | None = None, level: str | None = None) -> list[SearchHit]:
        query = standalone_question(question, history, self.options.followup, self.llm)
        vector = self.embedder.embed_one(query)
        filters = {"category": category, "level": level, "min_score": min_score}
        pool = max(self.options.candidates, top_k) if self.options.hybrid or self.options.rerank else top_k
        hits = {(h.doc_id, h.chunk_index): h for h in self.store.search(vector, top_k=pool, **filters)}
        ranking = list(hits)

        if self._bm25:
            lexical = self._bm25.search(query, pool)
            # the DB applies the filters and adds the cosine score for chunks that only BM25 found
            known = self.store.search(vector, top_k=10 * pool, doc_ids=sorted({d for d, _ in lexical}), **filters)
            found = {(h.doc_id, h.chunk_index): h for h in known}
            hits = {**found, **hits}
            ranking = reciprocal_rank_fusion([ranking, [key for key in lexical if key in found]])

        if self._reranker and ranking:
            ranking = ranking[:pool]
            ranking = [ranking[i] for i in self._reranker.order(query, [hits[key].content for key in ranking])]

        if self._notation and (doc_id := self._notation.lookup(query)):
            # An exact notation match is certain, so it goes first and is not subject to the similarity threshold.
            # It stays above the reranker, which cannot know that E97 belongs to "E60-E99".
            exact = {(h.doc_id, h.chunk_index): h
                     for h in self.store.search(vector, top_k=top_k, doc_ids=[doc_id], category=category, level=level)}
            hits = {**hits, **exact}
            ordered = [key for key in ranking if key in exact]
            ordered += [key for key in exact if key not in ordered]
            ranking = ordered + [key for key in ranking if key not in exact]

        return [hits[key] for key in ranking[:top_k]]
