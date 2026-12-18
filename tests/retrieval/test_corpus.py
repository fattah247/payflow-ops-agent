import subprocess
from pathlib import Path

import pytest

from payflow_ops_agent.retrieval.corpus import OPERATIONAL_DOCS, CorpusError, read_corpus


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


@pytest.fixture
def payflow_checkout(tmp_path: Path) -> Path:
    """A tiny PayFlow-shaped repository: two ADRs, the operational docs, and excluded files."""
    repo = tmp_path / "payflow"
    (repo / "docs" / "adr").mkdir(parents=True)
    (repo / "docs" / "adr" / "002-b.md").write_text("# 002 B\n\n## Context\n\nb\n")
    (repo / "docs" / "adr" / "001-a.md").write_text("# 001 A\n\n## Context\n\na\n")
    (repo / "docs" / "adr" / "notes.txt").write_text("not markdown\n")
    for path in OPERATIONAL_DOCS:
        (repo / path).write_text(f"# {path}\n\n## Section\n\nbody\n")
    (repo / "docs" / "interview-defense.md").write_text("# Not operational\n")
    (repo / "docs" / "demo-flow.md").write_text("# Not operational\n")
    git(repo, "init", "-q")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", ".")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "docs")
    return repo


def test_reads_the_adrs_and_operational_docs_at_a_commit(payflow_checkout: Path) -> None:
    commit = git(payflow_checkout, "rev-parse", "HEAD")
    documents = read_corpus(payflow_checkout, commit[:7])
    assert [d.path for d in documents] == [
        "docs/adr/001-a.md",
        "docs/adr/002-b.md",
        *OPERATIONAL_DOCS,
    ]
    assert {d.commit for d in documents} == {commit}


def test_reads_the_commit_not_the_working_tree(payflow_checkout: Path) -> None:
    (payflow_checkout / "docs" / "adr" / "001-a.md").write_text("# changed since the commit\n")
    [first, *_] = read_corpus(payflow_checkout, "HEAD")
    assert first.text.startswith("# 001 A")


def test_an_unknown_revision_is_a_clear_error(payflow_checkout: Path) -> None:
    with pytest.raises(CorpusError, match="rev-parse"):
        read_corpus(payflow_checkout, "nope")


def test_a_missing_document_is_a_clear_error(payflow_checkout: Path) -> None:
    git(payflow_checkout, "rm", "-q", "docs/runbook.md")
    git(payflow_checkout, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "rm")
    with pytest.raises(CorpusError, match=r"docs/runbook\.md"):
        read_corpus(payflow_checkout, "HEAD")


def test_not_a_repository(tmp_path: Path) -> None:
    with pytest.raises(CorpusError):
        read_corpus(tmp_path, "HEAD")
