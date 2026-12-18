from pathlib import Path

import pytest

from payflow_ops_agent import cli
from payflow_ops_agent.settings import Settings

from .fakes import FakeEmbedder, MemoryStore
from .test_corpus import payflow_checkout  # noqa: F401 (fixture)


def test_missing_settings_exit_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.main(["index-runbooks"]) == cli.EXIT_USAGE
    assert "PAYFLOW_DOCS_DIR is not set" in capsys.readouterr().err


def test_indexes_with_the_configured_embedder_and_store(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payflow_checkout: Path,  # noqa: F811
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNBOOK_DATABASE_URL", "postgresql://unused")
    store = MemoryStore()
    seen: list[Settings] = []

    def embedder(settings: Settings) -> FakeEmbedder:
        seen.append(settings)
        return FakeEmbedder()

    monkeypatch.setattr(cli, "build_embedder", embedder)
    monkeypatch.setattr(cli, "RunbookStore", lambda url: store)
    code = cli.main(["index-runbooks", "--docs-dir", str(payflow_checkout), "--commit", "HEAD"])
    assert code == 0
    assert capsys.readouterr().out.startswith("indexed 10 chunks from 10 documents at PayFlow ")
    assert seen[0].embedding_model == "sentence-transformers/all-MiniLM-L6-v2"


def test_the_pinned_commit_missing_from_the_checkout_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payflow_checkout: Path,  # noqa: F811
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNBOOK_DATABASE_URL", "postgresql://nobody@127.0.0.1:9/none")
    monkeypatch.setattr(cli, "build_embedder", lambda settings: FakeEmbedder())
    code = cli.main(["index-runbooks", "--docs-dir", str(payflow_checkout)])
    assert code == cli.EXIT_USAGE
    assert "git rev-parse --verify 75067db^{commit} failed" in capsys.readouterr().err


def test_an_unreachable_database_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    payflow_checkout: Path,  # noqa: F811
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNBOOK_DATABASE_URL", "postgresql://nobody@127.0.0.1:9/none")
    monkeypatch.setattr(cli, "build_embedder", lambda settings: FakeEmbedder())
    args = ["index-runbooks", "--docs-dir", str(payflow_checkout), "--commit", "HEAD"]
    assert cli.main(args) == cli.EXIT_USAGE
    assert "cannot reach the runbook database" in capsys.readouterr().err
