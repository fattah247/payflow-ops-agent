"""Searches the runbook index at one PayFlow commit, by meaning and by words together."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from payflow_ops_agent.retrieval.embedder import Embedder


class SearchStore(Protocol):
    def search(
        self, commit_prefix: str, vector: Sequence[float], k: int, *, query: str
    ) -> list[tuple[str, str, str, str, float]]: ...


@dataclass(frozen=True)
class Passage:
    path: str
    heading_path: str
    text: str
    commit: str
    score: float


class Searcher(Protocol):
    """What search_runbooks needs: the commit it searches, and the search itself."""

    @property
    def commit(self) -> str: ...

    def search(self, query: str, k: int) -> list[Passage]: ...


class RunbookSearcher:
    def __init__(self, embedder: Embedder, store: SearchStore, commit: str) -> None:
        self.embedder = embedder
        self.store = store
        self.commit = commit

    def search(self, query: str, k: int) -> list[Passage]:
        [vector] = self.embedder.embed([query])
        rows = self.store.search(self.commit, vector, k, query=query)
        return [Passage(*row) for row in rows]
