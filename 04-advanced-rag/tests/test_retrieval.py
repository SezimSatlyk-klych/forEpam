import json
from pathlib import Path

import pytest

from chessrag.documents import chunk_document, load_documents
from chessrag.retrieval import (AdvancedRetriever, BM25Index, NotationIndex, RetrievalOptions, eco_ranges, opening_moves,
                                reciprocal_rank_fusion, standalone_question, tokenize)
from chessrag.store import SearchHit

ROOT = Path(__file__).resolve().parent.parent
DOCS = load_documents(ROOT / "data")
NOTATION = NotationIndex({d.id: (d.eco, d.moves) for d in DOCS if d.eco})


def test_tokenize_drops_move_numbers_and_stopwords():
    assert tokenize("What is 3...Nxe4 after 1.e4 e5?") == ["nxe4", "after", "e4", "e5"]
    assert tokenize("pins") == tokenize("pin")


def test_bm25_prefers_the_chunk_with_the_rare_term():
    index = BM25Index({("a", 0): "rook pawn king", ("b", 0): "rook zugzwang king", ("c", 0): "rook king"})
    assert index.search("zugzwang rook", 3)[0] == ("b", 0)
    assert index.search("nothing matches", 3) == []


def test_rrf_rewards_agreement():
    a, b, c = ("a", 0), ("b", 0), ("c", 0)
    assert reciprocal_rank_fusion([[a, b], [c, b]])[0] == b


def test_eco_ranges():
    assert eco_ranges("C50-C54") == [(250, 254)]
    assert eco_ranges("D02, A46") == [(302, 302), (46, 46)]


def test_opening_moves():
    assert opening_moves("after 1.e4 e5 2.Nf3 Nc6 3.Bb5?") == ["e4", "e5", "Nf3", "Nc6", "Bb5"]
    assert opening_moves("What is 3...Nxe4?") == []


@pytest.mark.parametrize("question, doc_id", [
    ("labelled C42", "opening-petrov-defence"),
    ("plans in E97?", "opening-kings-indian-defence"),
    ("D15 main line", "opening-slav-defence"),  # inside the Queen's Gambit range too, the narrower range wins
    ("after 1.d4 d5 2.c4 c6 3.Nf3", "opening-slav-defence"),
    ("after 1.d4 d5 2.c4 dxc4", "opening-queens-gambit"),
    ("What do I play against 1.d4?", None),  # one move does not identify an opening
    ("How do I win the Lucena position?", None),
])
def test_notation_lookup(question, doc_id):
    assert NOTATION.lookup(question) == doc_id


HISTORY = [{"role": "user", "content": "What is the Dutch Defence?"}, {"role": "assistant", "content": "1.d4 f5."}]


def test_followup_is_completed_and_a_new_topic_is_not():
    assert standalone_question("Does it have drawbacks?", HISTORY, "previous") == "What is the Dutch Defence? Does it have drawbacks?"
    new_topic = "Which weekday is reserved for endgame training sessions?"
    assert standalone_question(new_topic, HISTORY, "previous") == new_topic
    assert standalone_question("Does it have drawbacks?", [], "previous") == "Does it have drawbacks?"
    assert standalone_question("Does it have drawbacks?", HISTORY, "off") == "Does it have drawbacks?"


class FakeStore:
    chunks = {("opening-petrov-defence", 0): "Petrov trap", ("x", 0): "bishop text", ("y", 0): "knight text"}

    def all_chunks(self):
        return self.chunks

    def openings(self):
        return {"opening-petrov-defence": ("C42-C43", "1.e4 e5 2.Nf3 Nf6")}

    def search(self, vector, top_k=5, doc_ids=None, min_score=0.0, **_):
        rows = [SearchHit(d, d, "opening", "beginner", None, "s", i, t, 0.5) for (d, i), t in self.chunks.items()
                if d in doc_ids] if doc_ids is not None else \
               [SearchHit(d, d, "opening", "beginner", None, "s", 0, self.chunks[(d, 0)], 0.6) for d in ("x", "y")]
        return rows[:top_k]


class FakeEmbedder:
    def embed_one(self, text):
        return [0.0]


class ReverseReranker:
    def order(self, query, texts):
        return list(range(len(texts)))[::-1]


def retrieve(question, **options):
    retriever = AdvancedRetriever(FakeEmbedder(), FakeStore(), RetrievalOptions(**options), reranker=ReverseReranker())
    return [h.doc_id for h in retriever.retrieve(question, top_k=2)]


def test_each_switch_changes_the_ranking():
    assert retrieve("knight in C42") == ["x", "y"]
    assert retrieve("knight in C42", hybrid=True) == ["y", "x"]
    assert retrieve("knight in C42", notation=True) == ["opening-petrov-defence", "x"]
    assert retrieve("knight in C42", rerank=True) == ["y", "x"]
    assert retrieve("knight in C42", notation=True, rerank=True) == ["opening-petrov-defence", "y"]


def test_evaluation_set_labels_exist_in_the_knowledge_base():
    chunks = [c.text for d in DOCS for c in chunk_document(d)]
    for q in json.loads((ROOT / "eval/questions.json").read_text(encoding="utf-8")):
        assert len(q["evidence"]) == len(q["facts"])
        for alternative in (a for alts in q["evidence"] for a in alts):
            assert sum(alternative in c for c in chunks) == 1, (q["id"], alternative)
