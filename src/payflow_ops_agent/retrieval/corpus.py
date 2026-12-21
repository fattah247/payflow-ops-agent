"""The documents to index: PayFlow's ADRs and operational docs, read from git at one commit.

Reading through git, not the working tree, means the index matches the pinned commit whatever
the local PayFlow checkout has checked out.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

ADR_DIR = "docs/adr"
OPERATIONAL_DOCS = (
    "docs/runbook.md",
    "docs/failure-scenarios.md",
    "docs/dev-scenarios.md",
    "docs/idempotency-keys.md",
    "docs/merchant-webhooks.md",
    "docs/settlement-certainty.md",
    "docs/architecture-flow.md",
    "docs/security-review.md",
)


class CorpusError(Exception):
    """The PayFlow checkout or commit can't be read."""


@dataclass(frozen=True)
class Document:
    path: str
    commit: str
    text: str


def read_corpus(repo: Path, revision: str) -> list[Document]:
    commit = _git(repo, "rev-parse", "--verify", f"{revision}^{{commit}}").strip()
    adrs = [
        name
        for name in _git(repo, "ls-tree", "--name-only", f"{commit}:{ADR_DIR}").splitlines()
        if name.endswith(".md")
    ]
    paths = [f"{ADR_DIR}/{name}" for name in sorted(adrs)] + list(OPERATIONAL_DOCS)
    return [Document(path, commit, _git(repo, "show", f"{commit}:{path}")) for path in paths]


def _git(repo: Path, *args: str) -> str:
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except FileNotFoundError as exc:
        raise CorpusError("git is not installed") from exc
    except subprocess.CalledProcessError as exc:
        raise CorpusError(f"git {' '.join(args)} failed in {repo}: {exc.stderr.strip()}") from exc
    return done.stdout
