"""Builds the runbook searcher from settings, when retrieval is set up and installed."""

import importlib.util
from collections.abc import Callable

from payflow_ops_agent.retrieval.embedder import Embedder, SentenceTransformerEmbedder
from payflow_ops_agent.retrieval.search import RunbookSearcher
from payflow_ops_agent.retrieval.store import RunbookStore
from payflow_ops_agent.settings import Settings


def retrieval_installed() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def default_embedder(settings: Settings) -> Embedder:
    return SentenceTransformerEmbedder(settings.embedding_model)


def searcher_from_settings(
    settings: Settings,
    *,
    embedder: Callable[[Settings], Embedder] = default_embedder,
    installed: Callable[[], bool] = retrieval_installed,
) -> RunbookSearcher | None:
    """None unless a runbook database is set and the retrieval extra is installed."""
    if settings.runbook_database_url is None or not installed():
        return None
    return RunbookSearcher(
        embedder(settings),
        RunbookStore(settings.require_runbook_database_url()),
        settings.payflow_docs_commit,
    )
