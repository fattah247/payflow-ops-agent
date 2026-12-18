from pathlib import Path

import pytest

from payflow_ops_agent.retrieval.indexer import index_runbooks

from .fakes import FakeEmbedder, MemoryStore
from .test_corpus import git, payflow_checkout  # noqa: F401 (fixture)


def test_indexes_every_chunk_at_the_commit(payflow_checkout: Path) -> None:  # noqa: F811
    embedder, store = FakeEmbedder(), MemoryStore()
    report = index_runbooks(payflow_checkout, "HEAD", embedder, store, batch_size=3)
    commit = git(payflow_checkout, "rev-parse", "HEAD")
    assert report.commit == commit
    assert report.documents == 10
    rows = store.rows[commit]
    assert report.chunks == len(rows) == 10
    assert [len(batch) for batch in embedder.calls] == [3, 3, 3, 1]
    assert embedder.calls[0][0] == "# 001 A › ## Context\n\na"
    assert all(len(vector) == 384 for _, vector in rows)


def test_reindexing_replaces_the_commits_rows(payflow_checkout: Path) -> None:  # noqa: F811
    store = MemoryStore()
    index_runbooks(payflow_checkout, "HEAD", FakeEmbedder(), store)
    index_runbooks(payflow_checkout, "HEAD", FakeEmbedder(), store)
    assert [len(rows) for rows in store.rows.values()] == [10]


def test_the_embedder_must_match_the_store(payflow_checkout: Path) -> None:  # noqa: F811
    with pytest.raises(ValueError, match="384"):
        index_runbooks(payflow_checkout, "HEAD", FakeEmbedder(dimensions=768), MemoryStore())
