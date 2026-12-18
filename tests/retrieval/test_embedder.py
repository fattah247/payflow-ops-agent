import importlib.util

import pytest

from payflow_ops_agent.retrieval.embedder import (
    DEFAULT_MODEL,
    RetrievalNotInstalledError,
    SentenceTransformerEmbedder,
)

from .fakes import FakeEmbedder

EXTRA_INSTALLED = importlib.util.find_spec("sentence_transformers") is not None


def test_the_default_model_is_the_settled_one() -> None:
    assert DEFAULT_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert SentenceTransformerEmbedder().model_name == DEFAULT_MODEL


@pytest.mark.skipif(EXTRA_INSTALLED, reason="the retrieval extra is installed here")
def test_without_the_extra_the_error_says_how_to_install_it() -> None:
    embedder = SentenceTransformerEmbedder()
    with pytest.raises(RetrievalNotInstalledError, match="uv sync --extra retrieval"):
        embedder.embed(["text"])


def test_the_fake_is_deterministic_and_normalized() -> None:
    fake = FakeEmbedder()
    first, again, other = fake.embed(["poll the provider", "poll the provider", "ledger"])
    assert first == again
    assert first != other
    assert abs(sum(value * value for value in first) - 1.0) < 1e-9
