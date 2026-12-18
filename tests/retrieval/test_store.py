"""The pgvector store. The integration test runs only when PGVECTOR_TEST_URL names a database."""

import os

import pytest

from payflow_ops_agent.retrieval.chunker import chunk_markdown
from payflow_ops_agent.retrieval.store import RunbookStore, StoreUnavailableError, vector_literal

from .fakes import FakeEmbedder

TEST_DATABASE = os.environ.get("PGVECTOR_TEST_URL")
# CI's pgvector job sets this, so the test fails there instead of skipping.
REQUIRED = os.environ.get("PGVECTOR_REQUIRED") == "1"
CHUNKS = chunk_markdown(
    "# 022 Status Sweeper\n\n## Context\n\nPayments wait.\n\n## Decision\n\nPoll the provider.\n",
    path="docs/adr/022.md",
    commit="test-commit",
)


def test_vector_literal() -> None:
    assert vector_literal([0.5, -1, 0.25]) == "[0.5,-1.0,0.25]"


def test_rows_are_checked_before_connecting() -> None:
    store = RunbookStore("postgresql://nobody@127.0.0.1:9/none")
    with pytest.raises(ValueError, match="one vector per chunk"):
        store.replace_commit("c", CHUNKS, [])
    with pytest.raises(ValueError, match="384 dimensions, not 3"):
        store.replace_commit("c", CHUNKS[:1], [[0.1, 0.2, 0.3]])


def test_an_unreachable_database_is_a_clear_error() -> None:
    store = RunbookStore("postgresql://nobody@127.0.0.1:9/none")
    with pytest.raises(StoreUnavailableError, match="docker compose up -d runbooks-db"):
        store.count("c")


@pytest.mark.skipif(
    TEST_DATABASE is None and not REQUIRED,
    reason="set PGVECTOR_TEST_URL to a pgvector database",
)
def test_replaces_a_commit_and_searches_by_cosine() -> None:
    import psycopg

    assert TEST_DATABASE is not None, "PGVECTOR_REQUIRED=1 but PGVECTOR_TEST_URL is unset"
    store = RunbookStore(TEST_DATABASE)
    embedder = FakeEmbedder()
    vectors = embedder.embed([chunk.embedding_input() for chunk in CHUNKS])
    store.replace_commit("other-commit", CHUNKS[:1], vectors[:1])
    store.replace_commit("test-commit", CHUNKS, vectors)
    store.replace_commit("test-commit", CHUNKS, vectors)
    assert store.count("test-commit") == len(CHUNKS)
    assert store.count("other-commit") == 1
    query = vector_literal(
        embedder.embed(["# 022 Status Sweeper › ## Decision\n\nPoll the provider."])[0]
    )
    with psycopg.connect(TEST_DATABASE) as connection:
        nearest = connection.execute(
            "SELECT heading_path FROM runbook_chunks WHERE commit = 'test-commit'"
            " ORDER BY embedding <=> %s::vector LIMIT 1",
            (query,),
        ).fetchone()
        indexes = connection.execute(
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'runbook_chunks'"
        ).fetchall()
        found = store.search("test-", embedder.embed(["Poll the provider."])[0], k=1)
        connection.execute(
            "DELETE FROM runbook_chunks WHERE commit IN ('test-commit', 'other-commit')"
        )
    assert nearest is not None
    assert nearest[0] == "# 022 Status Sweeper › ## Decision"
    [(path, heading, _, commit, score)] = found
    assert (path, heading, commit) == (
        "docs/adr/022.md",
        "# 022 Status Sweeper › ## Decision",
        "test-commit",
    )
    assert 0 < score <= 1
    assert any("hnsw" in row[0] and "vector_cosine_ops" in row[0] for row in indexes)
