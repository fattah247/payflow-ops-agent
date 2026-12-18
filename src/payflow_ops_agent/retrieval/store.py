"""The runbook_chunks table in the agent's own PostgreSQL with pgvector (never PayFlow's DB)."""

from collections.abc import Sequence
from typing import Any

from payflow_ops_agent.retrieval.chunker import Chunk
from payflow_ops_agent.retrieval.embedder import RetrievalNotInstalledError

DIMENSIONS = 384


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
        self, commit_prefix: str, vector: Sequence[float], k: int
    ) -> list[tuple[str, str, str, str, float]]:
        """The k chunks nearest to `vector` by cosine, from the commit `commit_prefix` names.

        Returns (path, heading_path, text, commit, score) with score = 1 - cosine distance.
        """
        literal = vector_literal(vector)
        with _connect(self._dsn) as connection:
            rows = connection.execute(
                "SELECT path, heading_path, text, commit, 1 - (embedding <=> %s::vector)"
                " FROM runbook_chunks WHERE starts_with(commit, %s)"
                " ORDER BY embedding <=> %s::vector LIMIT %s",
                (literal, commit_prefix, literal, k),
            ).fetchall()
        return [(str(r[0]), str(r[1]), str(r[2]), str(r[3]), float(r[4])) for r in rows]

    def count(self, commit: str) -> int:
        with _connect(self._dsn) as connection:
            self.ensure_schema(connection)
            row = connection.execute(
                "SELECT count(*) FROM runbook_chunks WHERE commit = %s", (commit,)
            ).fetchone()
        return int(row[0])
