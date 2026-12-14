"""PostgreSQL + pgvector storage and vector search."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from .documents import Chunk, Document


@dataclass
class SearchHit:
    doc_id: str
    title: str
    category: str
    level: str
    eco: str | None
    source: str
    chunk_index: int
    content: str
    score: float  # cosine similarity, 1.0 = identical


class VectorStore:
    def __init__(self, database_url: str, dim: int):
        self.dim = dim
        self.conn = psycopg.connect(database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

    def close(self) -> None:
        self.conn.close()

    # ---------- schema ----------
    def init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id          text PRIMARY KEY,
                title       text NOT NULL,
                category    text NOT NULL,
                level       text NOT NULL,
                tags        text[] NOT NULL DEFAULT '{}',
                eco         text,
                moves       text,
                side        text,
                source      text NOT NULL,
                content     text NOT NULL,
                updated_at  timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        self.conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id           bigserial PRIMARY KEY,
                doc_id       text NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index  int NOT NULL,
                content      text NOT NULL,
                content_hash text NOT NULL,
                embedding    vector({self.dim}) NOT NULL,
                UNIQUE (doc_id, chunk_index)
            )
            """
        )
        existing = self.conn.execute(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
        ).fetchone()[0]
        if existing != self.dim:
            raise RuntimeError(
                f"Table chunks stores vector({existing}) but EMBEDDING_DIM={self.dim}. "
                "Run `python -m chessrag.ingest --reset` to rebuild the index."
            )
        # HNSW index for approximate nearest-neighbour search by cosine distance
        self.conn.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
        )
        self.conn.execute("CREATE INDEX IF NOT EXISTS documents_category_idx ON documents (category)")

    def reset(self) -> None:
        self.conn.execute("DROP TABLE IF EXISTS chunks")
        self.conn.execute("DROP TABLE IF EXISTS documents")

    # ---------- writes ----------
    def upsert_document(self, doc: Document) -> None:
        self.conn.execute(
            """
            INSERT INTO documents (id, title, category, level, tags, eco, moves, side, source, content)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title, category = EXCLUDED.category, level = EXCLUDED.level,
                tags = EXCLUDED.tags, eco = EXCLUDED.eco, moves = EXCLUDED.moves, side = EXCLUDED.side,
                source = EXCLUDED.source, content = EXCLUDED.content, updated_at = now()
            """,
            (doc.id, doc.title, doc.category, doc.level, doc.tags, doc.eco, doc.moves, doc.side, doc.source, doc.text),
        )

    def chunk_hashes(self, doc_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT content_hash FROM chunks WHERE doc_id = %s ORDER BY chunk_index", (doc_id,)
        ).fetchall()
        return [r[0] for r in rows]

    def replace_chunks(self, doc_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        with self.conn.transaction():
            self.conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
            with self.conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO chunks (doc_id, chunk_index, content, content_hash, embedding) VALUES (%s, %s, %s, %s, %s)",
                    [
                        (doc_id, c.index, c.text, c.hash, np.asarray(e, dtype=np.float32))
                        for c, e in zip(chunks, embeddings, strict=True)
                    ],
                )

    def delete_documents_except(self, keep_ids: list[str]) -> int:
        cur = self.conn.execute("DELETE FROM documents WHERE NOT (id = ANY(%s))", (keep_ids,))
        return cur.rowcount

    # ---------- reads ----------
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        category: str | None = None,
        level: str | None = None,
        min_score: float = 0.0,
        doc_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        """Cosine-similarity search with optional metadata filters.

        With `doc_ids` only these documents are scored, by an exact scan: an HNSW scan filters after it has
        picked its neighbours, so it could silently miss the requested documents."""
        vec = np.asarray(query_embedding, dtype=np.float32)
        order_by = "c.embedding <=> %(q)s" if doc_ids is None else "(c.embedding <=> %(q)s) + 0"  # "+ 0" skips the index
        rows = self.conn.execute(
            f"""
            SELECT d.id, d.title, d.category, d.level, d.eco, d.source, c.chunk_index, c.content,
                   1 - (c.embedding <=> %(q)s) AS score
            FROM chunks c
            JOIN documents d ON d.id = c.doc_id
            WHERE (%(category)s::text IS NULL OR d.category = %(category)s)
              AND (%(level)s::text IS NULL OR d.level = %(level)s)
              AND (%(doc_ids)s::text[] IS NULL OR d.id = ANY(%(doc_ids)s))
            ORDER BY {order_by}
            LIMIT %(k)s
            """,
            {"q": vec, "category": category, "level": level, "doc_ids": doc_ids, "k": top_k},
        ).fetchall()
        hits = [SearchHit(*row[:8], score=float(row[8])) for row in rows]
        return [h for h in hits if h.score >= min_score]

    def all_chunks(self) -> dict[tuple[str, int], str]:
        rows = self.conn.execute("SELECT doc_id, chunk_index, content FROM chunks ORDER BY doc_id, chunk_index").fetchall()
        return {(doc_id, index): content for doc_id, index, content in rows}

    def openings(self) -> dict[str, tuple[str | None, str | None]]:
        """Notation annotations: document id -> (ECO codes, moves)."""
        rows = self.conn.execute("SELECT id, eco, moves FROM documents WHERE eco IS NOT NULL OR moves IS NOT NULL").fetchall()
        return {doc_id: (eco, moves) for doc_id, eco, moves in rows}

    def stats(self) -> dict:
        docs = self.conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        chunks = self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        by_category = dict(
            self.conn.execute("SELECT category, count(*) FROM documents GROUP BY category ORDER BY category").fetchall()
        )
        return {"documents": docs, "chunks": chunks, "by_category": by_category}
