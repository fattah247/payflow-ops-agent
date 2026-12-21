"""Indexes PayFlow's docs at one commit: read, chunk, embed, and replace that commit's rows."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from payflow_ops_agent.retrieval.chunker import Chunk, chunk_markdown
from payflow_ops_agent.retrieval.corpus import read_corpus
from payflow_ops_agent.retrieval.embedder import Embedder


class ChunkStore(Protocol):
    dimensions: int

    def replace_commit(
        self, commit: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> int: ...


@dataclass(frozen=True)
class IndexReport:
    commit: str
    documents: int
    chunks: int


def index_runbooks(
    repo: Path, revision: str, embedder: Embedder, store: ChunkStore, *, batch_size: int = 64
) -> IndexReport:
    if embedder.dimensions != store.dimensions:
        raise ValueError(
            f"the embedder makes {embedder.dimensions}-dimension vectors; the store holds"
            f" {store.dimensions}"
        )
    documents = read_corpus(repo, revision)
    commit = documents[0].commit
    chunks = [
        chunk
        for document in documents
        for chunk in chunk_markdown(document.text, path=document.path, commit=commit)
    ]
    vectors: list[list[float]] = []
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors.extend(embedder.embed([chunk.embedding_input() for chunk in batch]))
    store.replace_commit(commit, chunks, vectors)
    return IndexReport(commit=commit, documents=len(documents), chunks=len(chunks))
