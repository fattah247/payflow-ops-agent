"""The runbook_chunks table in the agent's own PostgreSQL with pgvector (never PayFlow's DB)."""

import re
from collections.abc import Sequence
from typing import Any

from payflow_ops_agent.retrieval.chunker import Chunk
from payflow_ops_agent.retrieval.embedder import RetrievalNotInstalledError

DIMENSIONS = 384
# Reciprocal rank fusion: each ranking adds 1 / (RRF_K + rank) to a chunk's score.
RRF_K = 60
# How deep each ranking goes before fusion.
CANDIDATES = 50
# Alert names in PayFlow's runbook, e.g. PayflowLedgerInvariantViolated: three or more humps.
ALERT_NAME = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+){2,}\b")

# One query, three rankings of the commit's chunks, fused: nearest by cosine; full-text matches
# of every word in the query; and chunks whose heading names an alert the query names exactly.
# OR-ing the words was measured too and only let long, wordy passages crowd out the right one.
HYBRID_SEARCH = f"""
WITH scoped AS (
    SELECT id, path, ordinal, heading_path, embedding, search_text
    FROM runbook_chunks WHERE starts_with(commit, %(commit)s)
),
q AS (
    SELECT websearch_to_tsquery('english', %(text)s) AS query
),
vector_rank AS (
    SELECT id, row_number() OVER (ORDER BY embedding <=> %(vector)s::vector) AS rank
    FROM scoped ORDER BY embedding <=> %(vector)s::vector LIMIT {CANDIDATES}
),
lexical_rank AS (
    SELECT s.id, row_number() OVER (ORDER BY ts_rank_cd(s.search_text, q.query) DESC, s.id)
        AS rank
    FROM scoped s, q WHERE s.search_text @@ q.query
    ORDER BY rank LIMIT {CANDIDATES}
),
alert_rank AS (
    SELECT s.id, row_number() OVER (ORDER BY s.path, s.ordinal) AS rank
    FROM scoped s
    WHERE EXISTS (
        SELECT 1 FROM unnest(%(alerts)s::text[]) AS a WHERE strpos(s.heading_path, a) > 0
    )
    ORDER BY rank LIMIT {CANDIDATES}
),
fused AS (
    SELECT id, sum(1.0 / ({RRF_K} + rank)) AS score
    FROM (
        SELECT * FROM vector_rank
        UNION ALL SELECT * FROM lexical_rank
        UNION ALL SELECT * FROM alert_rank
    ) AS ranks
    GROUP BY id
)
SELECT c.path, c.heading_path, c.text, c.commit, f.score
FROM fused f JOIN runbook_chunks c USING (id)
ORDER BY f.score DESC, c.path, c.ordinal
LIMIT %(k)s
"""


class StoreUnavailableError(Exception):
    """The runbook database can't be reached."""


def _connect(dsn: str) -> Any:
    try:
        import psycopg
    except ImportError as exc:
        raise RetrievalNotInstalledError(
            "runbook retrieval needs the optional dependencies: uv sync --extra retrieval"
        ) from exc
    try:
        return psycopg.connect(dsn, connect_timeout=10)
    except psycopg.OperationalError as exc:
        raise StoreUnavailableError(
            f"cannot reach the runbook database ({str(exc).strip()}); start it with"
            " docker compose up -d runbooks-db"
        ) from exc


def vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(float(value)) for value in vector) + "]"


class RunbookStore:
    def __init__(self, dsn: str, dimensions: int = DIMENSIONS) -> None:
        self._dsn = dsn
        self.dimensions = dimensions

    def ensure_schema(self, connection: Any) -> None:
        size = int(self.dimensions)
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS runbook_chunks (
                id bigserial PRIMARY KEY,
                path text NOT NULL,
                heading_path text NOT NULL,
                ordinal integer NOT NULL,
                text text NOT NULL,
                commit text NOT NULL,
                embedding vector({size}) NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS runbook_chunks_embedding"
            " ON runbook_chunks USING hnsw (embedding vector_cosine_ops)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS runbook_chunks_commit ON runbook_chunks (commit)"
        )
        # Added in place to an older table too: PostgreSQL fills a stored generated column itself.
        connection.execute(
            "ALTER TABLE runbook_chunks ADD COLUMN IF NOT EXISTS search_text tsvector"
            " GENERATED ALWAYS AS (to_tsvector('english', heading_path || ' ' || text)) STORED"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS runbook_chunks_search_text"
            " ON runbook_chunks USING gin (search_text)"
        )

    def replace_commit(
        self, commit: str, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
    ) -> int:
        """Replace every row for `commit` in one transaction; readers never see half an index."""
        if len(chunks) != len(vectors):
            raise ValueError("one vector per chunk")
        wrong = [len(vector) for vector in vectors if len(vector) != self.dimensions]
        if wrong:
            raise ValueError(f"vectors must have {self.dimensions} dimensions, not {wrong[0]}")
        with _connect(self._dsn) as connection:
            self.ensure_schema(connection)
            with connection.transaction():
                connection.execute("DELETE FROM runbook_chunks WHERE commit = %s", (commit,))
                with connection.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO runbook_chunks"
                        " (path, heading_path, ordinal, text, commit, embedding)"
                        " VALUES (%s, %s, %s, %s, %s, %s::vector)",
                        [
                            (c.path, c.heading_path, c.ordinal, c.text, commit, vector_literal(v))
                            for c, v in zip(chunks, vectors, strict=True)
                        ],
                    )
        return len(chunks)

    def search(
        self, commit_prefix: str, vector: Sequence[float], k: int, *, query: str
    ) -> list[tuple[str, str, str, str, float]]:
        """The k chunks of the commit `commit_prefix` names that best answer `query`.

        Returns (path, heading_path, text, commit, score), where score is the fused
        reciprocal-rank score of the vector, full-text and alert-name rankings.
        """
        params = {
            "commit": commit_prefix,
            "text": query,
            "vector": vector_literal(vector),
            "alerts": alert_names(query),
            "k": k,
        }
        import psycopg

        # No schema change here: ALTER TABLE would lock out every other search.
        with _connect(self._dsn) as connection:
            try:
                rows = connection.execute(HYBRID_SEARCH, params).fetchall()
            except (psycopg.errors.UndefinedColumn, psycopg.errors.UndefinedTable) as exc:
                raise StoreUnavailableError(
                    "the runbook index predates full-text search; run ops-agent index-runbooks"
                ) from exc
        return [(str(r[0]), str(r[1]), str(r[2]), str(r[3]), float(r[4])) for r in rows]

    def count(self, commit: str) -> int:
        with _connect(self._dsn) as connection:
            self.ensure_schema(connection)
            row = connection.execute(
                "SELECT count(*) FROM runbook_chunks WHERE commit = %s", (commit,)
            ).fetchone()
        return int(row[0])


def alert_names(query: str) -> list[str]:
    """The CamelCase alert names a query mentions, in order, without repeats."""
    return list(dict.fromkeys(ALERT_NAME.findall(query)))
