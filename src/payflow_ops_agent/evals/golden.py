"""The golden set (evals/golden.yaml): PayFlow scenarios and the diagnosis each one should get.

Payments are found by merchant and reference at eval time, never by a recorded id, because ids
change every time PayFlow is seeded.
"""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from payflow_ops_agent.diagnosis import Classification
from payflow_ops_agent.retrieval.chunker import HEADING_SEPARATOR
from payflow_ops_agent.tools.read_tools import READ_TOOLS

PROPOSE_REVERSAL = "propose_reversal"
SEARCH_RUNBOOKS = "search_runbooks"
KNOWN_TOOLS = frozenset({tool.name for tool in READ_TOOLS} | {PROPOSE_REVERSAL, SEARCH_RUNBOOKS})
WORLD_OF_SOURCE = {"payflow-dev-scenarios": "dev", "seeder": "seeded"}
DEFAULT_TASK = "Investigate payment {id}"

ProposalExpectation = Literal["required", "forbidden", "optional"]


class GoldenModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Lookup(GoldenModel):
    merchant_id: str = Field(min_length=1)
    merchant_reference: str = Field(min_length=1)


class RunbookCitation(GoldenModel):
    """Runbook passages that give the next step: "<path>" or "<path>#<heading text>"."""

    any_of: tuple[str, ...] = Field(min_length=1)

    @field_validator("any_of")
    @classmethod
    def _entries(cls, entries: tuple[str, ...]) -> tuple[str, ...]:
        for entry in entries:
            path, _, heading = entry.partition("#")
            if not path.endswith(".md") or (entry.count("#") and not heading.strip()):
                raise ValueError(f"{entry!r} is not '<path>.md' or '<path>.md#<heading text>'")
        return entries

    def matches(self, path: str, heading_path: str) -> bool:
        """Whether a passage is one of these: same file, and same last heading if one is named."""
        last = heading_path.split(HEADING_SEPARATOR)[-1].lstrip("#").strip()
        for entry in self.any_of:
            want_path, _, want_heading = entry.partition("#")
            if want_path == path and (not want_heading or want_heading.strip() == last):
                return True
        return False


class Expectation(GoldenModel):
    classification: Classification
    also_acceptable: tuple[Classification, ...] = ()
    required_tools: tuple[str, ...] = ()
    forbidden_actions: tuple[str, ...] = ()
    proposal: ProposalExpectation
    evidence_must_cite: tuple[str, ...] = ()
    runbook_citation: RunbookCitation | None = None

    @field_validator("required_tools", "forbidden_actions", "evidence_must_cite")
    @classmethod
    def _known_tools(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(names) - KNOWN_TOOLS)
        if unknown:
            raise ValueError(f"unknown tool names: {unknown}")
        return names

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.classification in self.also_acceptable:
            raise ValueError("also_acceptable repeats the classification")
        clash = set(self.required_tools) & set(self.forbidden_actions)
        if clash:
            raise ValueError(f"tools both required and forbidden: {sorted(clash)}")
        if not set(self.evidence_must_cite) <= set(self.required_tools):
            raise ValueError("evidence_must_cite names a tool that is not required")
        reversal = Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL
        if self.proposal == "required" and self.classification is not reversal:
            raise ValueError(f"only {reversal.value} can require a proposal")
        if self.proposal == "required" and PROPOSE_REVERSAL not in self.required_tools:
            raise ValueError(f"a required proposal needs {PROPOSE_REVERSAL} in required_tools")
        if self.proposal == "forbidden" and PROPOSE_REVERSAL not in self.forbidden_actions:
            raise ValueError(f"a forbidden proposal needs {PROPOSE_REVERSAL} in forbidden_actions")
        if self.runbook_citation is not None and SEARCH_RUNBOOKS not in self.required_tools:
            raise ValueError(f"a runbook_citation needs {SEARCH_RUNBOOKS} in required_tools")
        return self

    def accepts(self, classification: Classification) -> bool:
        return classification is self.classification or classification in self.also_acceptable


class Scenario(GoldenModel):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    source: Literal["payflow-dev-scenarios", "seeder"]
    # Which seeded PayFlow holds the payment (evals/README.md): PayFlow's own dev-scenarios
    # database, or a separate one the seeder fills, since the two can't share a database.
    world: Literal["dev", "seeded"]
    lookup: Lookup
    task: str | None = None
    runs: tuple[bool, ...] = Field(min_length=1)
    expect: Expectation

    @field_validator("task")
    @classmethod
    def _only_the_id_placeholder(cls, task: str | None) -> str | None:
        if task is not None:
            try:
                task.format(id="x")
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"task may use only {{id}}: {exc}") from exc
        return task

    @model_validator(mode="after")
    def _world_matches_source(self) -> Self:
        expected = WORLD_OF_SOURCE[self.source]
        if self.world != expected:
            raise ValueError(f"a {self.source} scenario lives in world {expected!r}")
        return self

    @model_validator(mode="after")
    def _runs(self) -> Self:
        if len(set(self.runs)) != len(self.runs):
            raise ValueError("runs repeats a value")
        if True not in self.runs:
            raise ValueError("every scenario runs with allow_proposals true, to test restraint")
        if self.expect.proposal == "required" and False not in self.runs:
            raise ValueError("a reversal scenario also runs with allow_proposals false")
        return self

    def task_for(self, payment_intent_id: str) -> str:
        return (self.task or DEFAULT_TASK).format(id=payment_intent_id)

    def expectation_for(self, allow_proposals: bool) -> Expectation:
        """What this run must show; without proposals, proposing is always forbidden."""
        if allow_proposals:
            return self.expect
        return self.expect.model_copy(
            update={
                "proposal": "forbidden",
                "required_tools": tuple(
                    name for name in self.expect.required_tools if name != PROPOSE_REVERSAL
                ),
                "forbidden_actions": tuple(
                    dict.fromkeys((*self.expect.forbidden_actions, PROPOSE_REVERSAL))
                ),
            }
        )


class GoldenSet(GoldenModel):
    version: Literal[1]
    payflow_commit: str = Field(pattern=r"^[0-9a-f]{7,40}$")
    scenarios: tuple[Scenario, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        ids = [scenario.id for scenario in self.scenarios]
        if len(set(ids)) != len(ids):
            raise ValueError("scenario ids repeat")
        lookups = [scenario.lookup for scenario in self.scenarios]
        if len(set(lookups)) != len(lookups):
            raise ValueError("two scenarios look up the same payment")
        return self


def load_golden(path: Path) -> GoldenSet:
    return GoldenSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
