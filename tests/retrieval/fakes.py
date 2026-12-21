"""A deterministic fake embedder and an in-memory store, so tests need no model and no database."""

import hashlib
import math
from collections.abc import Sequence

from payflow_ops_agent.retrieval.chunker import Chunk

DIMENSIONS = 384


class FakeEmbedder:
    """Hashes words into a normalized vector: the same text always gets the same vector."""

    def __init__(self, dimensions: int = DIMENSIONS) -> None:
        self._dimensions = dimensions
        self.calls: list[list[str]] = []

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for word in text.lower().split():
            slot = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self._dimensions
            vector[slot] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class MemoryStore:
    def __init__(self, dimensions: int = DIMENSIONS) -> None:
        self.dimensions = dimensions
        self.rows: dict[str, list[tuple[Chunk, list[float]]]] = {}

    def replace_commit(
        self, commit: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> int:
        self.rows[commit] = [(c, list(v)) for c, v in zip(chunks, vectors, strict=True)]
        return len(chunks)

    def search(
        self, commit_prefix: str, vector: Sequence[float], k: int, *, query: str = ""
    ) -> list[tuple[str, str, str, str, float]]:
        """Cosine nearest neighbours only; the full-text half is tested against PostgreSQL."""
        scored = [
            (sum(a * b for a, b in zip(vector, stored, strict=True)), chunk, commit)
            for commit, rows in self.rows.items()
            if commit.startswith(commit_prefix)
            for chunk, stored in rows
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            (chunk.path, chunk.heading_path, chunk.text, commit, score)
            for score, chunk, commit in scored[:k]
        ]
