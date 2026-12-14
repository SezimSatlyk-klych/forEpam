"""Dataset loading, validation and chunking."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = {"opening", "tactic", "endgame", "strategy", "repertoire"}
LEVELS = {"beginner", "intermediate", "advanced"}
REQUIRED = ("id", "title", "category", "level", "tags", "source", "content")


@dataclass
class Document:
    id: str
    title: str
    category: str
    level: str
    tags: list[str]
    source: str
    content: list[str]
    eco: str | None = None
    moves: str | None = None
    side: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(self.content)


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def load_documents(data_dir: str | Path) -> list[Document]:
    docs: list[Document] = []
    seen: set[str] = set()
    for path in sorted(Path(data_dir).glob("*.json")):
        for raw in json.loads(path.read_text(encoding="utf-8")):
            missing = [k for k in REQUIRED if not raw.get(k)]
            if missing:
                raise ValueError(f"{path.name}: {raw.get('id', '?')} is missing {missing}")
            if raw["category"] not in CATEGORIES:
                raise ValueError(f"{path.name}: {raw['id']} has unknown category {raw['category']!r}")
            if raw["level"] not in LEVELS:
                raise ValueError(f"{path.name}: {raw['id']} has unknown level {raw['level']!r}")
            if raw["id"] in seen:
                raise ValueError(f"Duplicate document id {raw['id']!r}")
            seen.add(raw["id"])
            known = {k: raw.pop(k, None) for k in ("id", "title", "category", "level", "tags", "source", "content", "eco", "moves", "side")}
            docs.append(Document(**known, extra=raw))
    return docs


def _header(doc: Document) -> str:
    parts = [doc.category, f"level: {doc.level}"]
    if doc.eco:
        parts.append(f"ECO {doc.eco}")
    lines = [f"{doc.title} ({', '.join(parts)})"]
    if doc.moves:
        lines.append(f"Moves: {doc.moves}")
    lines.append(f"Tags: {', '.join(doc.tags)}")
    return "\n".join(lines)


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    parts, current = [], ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: Document, max_chars: int = 600) -> list[Chunk]:
    """Pack paragraphs into chunks of at most ~max_chars and prefix each chunk with
    the document header (title, category, ECO, moves, tags). The header gives every
    chunk enough context to be retrieved and understood on its own."""
    pieces: list[str] = []
    for paragraph in doc.content:
        pieces.extend(_split_long(paragraph.strip(), max_chars))

    bodies, current = [], ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > max_chars:
            bodies.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        bodies.append(current)

    header = _header(doc)
    return [Chunk(doc.id, i, f"{header}\n\n{body}") for i, body in enumerate(bodies)]
