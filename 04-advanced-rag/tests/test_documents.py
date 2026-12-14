from pathlib import Path

from chessrag.documents import CATEGORIES, chunk_document, load_documents

DATA = Path(__file__).resolve().parent.parent / "data"


def test_dataset_is_valid_and_covers_all_categories():
    docs = load_documents(DATA)
    assert len(docs) >= 50
    assert {d.category for d in docs} == CATEGORIES
    assert len({d.id for d in docs}) == len(docs)
    for d in docs:
        assert d.tags and d.source and len(d.text) > 200
        if d.category == "opening":
            assert d.eco and d.moves


def test_chunks_have_header_and_respect_size():
    docs = load_documents(DATA)
    for doc in docs:
        chunks = chunk_document(doc, max_chars=900)
        assert chunks
        assert [c.index for c in chunks] == list(range(len(chunks)))
        for c in chunks:
            assert c.text.startswith(doc.title)
            body = c.text.split("\n\n", 1)[1]
            assert len(body) <= 900 + 50  # a single sentence may slightly exceed the limit


def test_chunk_hash_is_stable():
    doc = load_documents(DATA)[0]
    assert [c.hash for c in chunk_document(doc)] == [c.hash for c in chunk_document(doc)]


def test_small_chunk_size_splits_long_documents():
    doc = load_documents(DATA)[0]
    assert len(chunk_document(doc, max_chars=200)) > len(chunk_document(doc, max_chars=2000))
