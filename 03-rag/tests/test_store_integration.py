"""Runs against a real pgvector DB when CHESSRAG_TEST_DB is set, e.g.
CHESSRAG_TEST_DB=postgresql://rag:rag@localhost:5434/chessrag_test pytest"""

import os

import numpy as np
import pytest

from chessrag.documents import Chunk, Document

DB = os.getenv("CHESSRAG_TEST_DB")
pytestmark = pytest.mark.skipif(not DB, reason="CHESSRAG_TEST_DB not set")


def doc(i, category):
    return Document(id=f"d{i}", title=f"Doc {i}", category=category, level="beginner", tags=["t"],
                    source="test", content=[f"text {i}"])


def test_search_orders_by_cosine_similarity_and_filters():
    from chessrag.store import VectorStore

    store = VectorStore(DB, dim=3)
    store.reset()
    store.init_schema()
    vectors = {0: [1, 0, 0], 1: [0.9, 0.1, 0], 2: [0, 1, 0]}
    for i, v in vectors.items():
        d = doc(i, "tactic" if i < 2 else "endgame")
        store.upsert_document(d)
        store.replace_chunks(d.id, [Chunk(d.id, 0, d.text)], [v])

    hits = store.search([1, 0, 0], top_k=3)
    assert [h.doc_id for h in hits] == ["d0", "d1", "d2"]
    assert hits[0].score == pytest.approx(1.0)

    assert [h.doc_id for h in store.search([1, 0, 0], category="endgame")] == ["d2"]
    assert [h.doc_id for h in store.search([1, 0, 0], min_score=0.5)] == ["d0", "d1"]

    assert store.delete_documents_except(["d0"]) == 2
    assert store.stats()["chunks"] == 1
    store.reset()
    store.close()
