"""Load the dataset, embed it and upload it to pgvector.

Usage:
    python -m chessrag.ingest            # incremental: only changed documents are re-embedded
    python -m chessrag.ingest --reset    # drop tables and rebuild everything
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import get_settings
from .documents import chunk_document, load_documents
from .embeddings import EmbeddingClient
from .store import VectorStore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def ingest(store: VectorStore, embedder: EmbeddingClient, data_dir: Path = DATA_DIR, max_chars: int = 600, log=print) -> dict:
    docs = load_documents(data_dir)
    stats = {"documents": len(docs), "embedded": 0, "unchanged": 0, "chunks": 0, "deleted": 0}
    for doc in docs:
        chunks = chunk_document(doc, max_chars=max_chars)
        stats["chunks"] += len(chunks)
        store.upsert_document(doc)
        if store.chunk_hashes(doc.id) == [c.hash for c in chunks]:
            stats["unchanged"] += 1
            continue
        embeddings = embedder.embed([c.text for c in chunks])
        store.replace_chunks(doc.id, chunks, embeddings)
        stats["embedded"] += 1
        log(f"  embedded {doc.id} ({len(chunks)} chunks)")
    stats["deleted"] = store.delete_documents_except([d.id for d in docs])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed the ChessMentor dataset and load it into pgvector")
    parser.add_argument("--reset", action="store_true", help="drop and recreate tables before loading")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--max-chars", type=int, default=600, help="max characters per chunk body")
    args = parser.parse_args()

    settings = get_settings()
    store = VectorStore(settings.database_url, settings.embedding_dim)
    if args.reset:
        store.reset()
        print("Tables dropped.")
    store.init_schema()

    embedder = EmbeddingClient(settings)
    print(f"Embedding with {settings.provider}:{settings.embedding_model} ({settings.embedding_dim} dims)")
    started = time.perf_counter()
    stats = ingest(store, embedder, args.data_dir, args.max_chars)
    elapsed = time.perf_counter() - started
    print(
        f"Done in {elapsed:.1f}s: {stats['documents']} documents, {stats['chunks']} chunks, "
        f"{stats['embedded']} embedded, {stats['unchanged']} unchanged, {stats['deleted']} deleted."
    )
    print("DB now:", store.stats())
    store.close()


if __name__ == "__main__":
    main()
