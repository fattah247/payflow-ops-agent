"""The pgvector store. The integration test runs only when PGVECTOR_TEST_URL names a database."""

import os
from collections.abc import Iterator

import pytest

from payflow_ops_agent.retrieval.chunker import HEADING_SEPARATOR, chunk_markdown
from payflow_ops_agent.retrieval.store import (
    RunbookStore,
    StoreUnavailableError,
    alert_names,
    vector_literal,
)

from .fakes import FakeEmbedder

TEST_DATABASE = os.environ.get("PGVECTOR_TEST_URL")
# CI's pgvector job sets this, so the test fails there instead of skipping.
REQUIRED = os.environ.get("PGVECTOR_REQUIRED") == "1"
CHUNKS = chunk_markdown(
    "# 022 Status Sweeper\n\n## Context\n\nPayments wait.\n\n## Decision\n\nPoll the provider.\n",
    path="docs/adr/022.md",
    commit="test-commit",
)


def test_alert_names_are_camelcase_words_of_three_humps() -> None:
    query = "PayflowLedgerInvariantViolated fired; see PayflowLedgerInvariantViolated and PayFlow"
    assert alert_names(query) == ["PayflowLedgerInvariantViolated"]
    assert alert_names("the ledger is wrong") == []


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
        found = store.search(
            "test-", embedder.embed(["Poll the provider."])[0], k=1, query="Poll the provider."
        )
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

    assert any("gin" in row[0] and "search_text" in row[0] for row in indexes)


RUNBOOK = chunk_markdown(
    "# Runbook\n\n"
    "## PayflowLedgerInvariantViolated (page)\n\nDo. Post a correcting journal entry.\n\n"
    "## PayflowPaymentsStuck (ticket)\n\nDo. Run the provider-call outbox.\n",
    path="docs/runbook.md",
    commit="hybrid-commit",
)


def unit(axis: int) -> list[float]:
    vector = [0.0] * 384
    vector[axis] = 1.0
    return vector


@pytest.fixture
def hybrid_store() -> Iterator[RunbookStore]:
    """Two runbook sections whose vectors point at different axes, so tests pick the vector rank."""
    if TEST_DATABASE is None:
        if REQUIRED:
            pytest.fail("PGVECTOR_REQUIRED=1 but PGVECTOR_TEST_URL is unset")
        pytest.skip("set PGVECTOR_TEST_URL to a pgvector database")
    store = RunbookStore(TEST_DATABASE)
    [ledger, stuck] = [c for c in RUNBOOK if c.heading_path.count(HEADING_SEPARATOR)]
    store.replace_commit("hybrid-commit", [ledger, stuck], [unit(0), unit(1)])
    yield store
    store.replace_commit("hybrid-commit", [], [])


def headings(rows: list[tuple[str, str, str, str, float]]) -> list[str]:
    return [row[1].split(HEADING_SEPARATOR)[-1] for row in rows]


@pytest.mark.skipif(TEST_DATABASE is None and not REQUIRED, reason="needs PGVECTOR_TEST_URL")
def test_an_exact_alert_name_wins_over_the_vector(hybrid_store: RunbookStore) -> None:
    # The vector points at the stuck-payments section; the query names the ledger alert.
    rows = hybrid_store.search("hybrid", unit(1), 2, query="PayflowLedgerInvariantViolated")
    assert headings(rows)[0] == "## PayflowLedgerInvariantViolated (page)"


@pytest.mark.skipif(TEST_DATABASE is None and not REQUIRED, reason="needs PGVECTOR_TEST_URL")
def test_matching_words_lift_a_passage_the_vector_ranks_second(hybrid_store: RunbookStore) -> None:
    rows = hybrid_store.search("hybrid", unit(1), 2, query="post a correcting journal")
    assert headings(rows)[0] == "## PayflowLedgerInvariantViolated (page)"
    # Without matching words or names, the vector order stands.
    rows = hybrid_store.search("hybrid", unit(1), 2, query="zebra")
    assert headings(rows) == [
        "## PayflowPaymentsStuck (ticket)",
        "## PayflowLedgerInvariantViolated (page)",
    ]


@pytest.mark.skipif(TEST_DATABASE is None and not REQUIRED, reason="needs PGVECTOR_TEST_URL")
def test_an_older_table_gets_the_full_text_column_filled_in_place(
    hybrid_store: RunbookStore,
) -> None:
    import psycopg

    assert TEST_DATABASE is not None
    with psycopg.connect(TEST_DATABASE) as connection:
        connection.execute("DROP INDEX IF EXISTS runbook_chunks_search_text")
        connection.execute("ALTER TABLE runbook_chunks DROP COLUMN IF EXISTS search_text")
    # Searching an index made before full-text search says to re-index; it never alters the table.
    with pytest.raises(StoreUnavailableError, match="ops-agent index-runbooks"):
        hybrid_store.search("hybrid", unit(1), 2, query="correcting journal")
    # Indexing (or counting) adds the column back, and PostgreSQL fills it for the rows it has.
    assert hybrid_store.count("hybrid-commit") == 2
    rows = hybrid_store.search("hybrid", unit(1), 2, query="correcting journal")
    assert headings(rows)[0] == "## PayflowLedgerInvariantViolated (page)"
