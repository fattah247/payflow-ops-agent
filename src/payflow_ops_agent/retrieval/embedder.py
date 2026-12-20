"""Turns text into vectors. The real model runs locally on CPU; tests use a fake."""

from collections.abc import Sequence
from typing import Any, Protocol

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class RetrievalNotInstalledError(Exception):
    """The optional `retrieval` dependencies are missing."""


class SentenceTransformerEmbedder:
    """A sentence-transformers model, loaded on first use. Vectors are normalized for cosine."""

    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RetrievalNotInstalledError(
                    "runbook retrieval needs the optional dependencies: uv sync --extra retrieval"
                ) from exc
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def dimensions(self) -> int:
        model = self._load()
        # sentence-transformers 6.3 renamed the method; older releases have only the old name.
        size = getattr(model, "get_embedding_dimension", None)
        dimensions: int = (size or model.get_sentence_embedding_dimension)()
        return dimensions

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._load().encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True
        )
        return [[float(value) for value in vector] for vector in vectors]
