"""Embeddings client: turns text chunks and user questions into vectors."""

from __future__ import annotations

from .config import Settings, make_openai_client


class EmbeddingClient:
    def __init__(self, settings: Settings, client=None, batch_size: int = 64):
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.send_dimensions = settings.embedding_send_dimensions
        self.batch_size = batch_size
        self._client = client or make_openai_client(settings)

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ").strip() for t in texts[start : start + self.batch_size]]
            kwargs = {"dimensions": self.dim} if self.send_dimensions else {}
            response = self._client.embeddings.create(model=self.model, input=batch, **kwargs)
            for item in sorted(response.data, key=lambda d: d.index):
                if len(item.embedding) != self.dim:
                    raise ValueError(
                        f"Model {self.model} returned {len(item.embedding)} dimensions, "
                        f"but EMBEDDING_DIM={self.dim}. Fix EMBEDDING_DIM in .env."
                    )
                vectors.append(item.embedding)
        return vectors

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
