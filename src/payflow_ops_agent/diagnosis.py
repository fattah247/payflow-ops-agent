"""The agent's final answer: a classification whose evidence points at this run's tool calls."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ID_MAX_LENGTH = 200
QUOTE_MAX_LENGTH = 60
REASON_MAX_LENGTH = 500


class Classification(StrEnum):
    OUTBOX_STUCK = "outbox_stuck"
    WEBHOOK_DELIVERY_FAILING = "webhook_delivery_failing"
    UNKNOWN_OUTCOME_NEEDS_REVERSAL = "unknown_outcome_needs_reversal"
    LEDGER_MISMATCH = "ledger_mismatch"
    STATEMENT_LINE_MISSING = "statement_line_missing"
    HEALTHY = "healthy"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tool_call_id: str = Field(
        min_length=1,
        max_length=ID_MAX_LENGTH,
        description="Id of a tool call made in this run whose result shows the finding.",
    )
    finding: str = Field(
        min_length=1, max_length=500, description="What that result shows, in one sentence."
    )


class Diagnosis(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    transaction_id: str = Field(
        min_length=1, max_length=ID_MAX_LENGTH, description="The payment that was investigated."
    )
    classification: Classification
    summary: str = Field(min_length=1, max_length=2000)
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)
    recommended_action: str = Field(min_length=1, max_length=1000)
    proposal_id: str | None = Field(
        default=None,
        max_length=ID_MAX_LENGTH,
        description="The proposal this run made in PayFlow, if any.",
    )
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _cites_evidence(self) -> "Diagnosis":
        if self.classification is not Classification.NEEDS_HUMAN_REVIEW and not self.evidence:
            raise ValueError("every classification but needs_human_review must cite a tool call")
        return self


REVERSAL = Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL


def diagnosis_schema() -> dict[str, Any]:
    return Diagnosis.model_json_schema()


RawAnswer = Mapping[str, object] | str


@dataclass(frozen=True)
class RunFacts:
    """What actually happened in the run, the ground truth a diagnosis is checked against."""

    transaction_id: str
    tool_call_ids: frozenset[str]
    proposal_ids: frozenset[str] = frozenset()


class DiagnosisRejectedError(Exception):
    def __init__(self, problems: list[str], facts: RunFacts) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems
        self.facts = facts

    def feedback(self) -> str:
        """The message the model gets for its one retry."""
        lines = ["Your diagnosis was rejected:"]
        lines += [f"- {problem}" for problem in self.problems]
        made = ", ".join(sorted(self.facts.tool_call_ids)) or "none"
        lines.append(f"Tool calls made in this run: {made}.")
        lines.append("Answer again with a corrected diagnosis that cites only those calls.")
        return "\n".join(lines)


def check_diagnosis(raw: RawAnswer, facts: RunFacts) -> Diagnosis:
    try:
        diagnosis = (
            Diagnosis.model_validate_json(raw)
            if isinstance(raw, str)
            else Diagnosis.model_validate(dict(raw))
        )
    except ValidationError as exc:
        raise DiagnosisRejectedError(_validation_problems(exc), facts) from exc
    problems = _grounding_problems(diagnosis, facts)
    if problems:
        raise DiagnosisRejectedError(problems, facts)
    return diagnosis


def _validation_problems(exc: ValidationError) -> list[str]:
    problems = []
    for error in exc.errors(include_url=False, include_input=False):
        where = ".".join(str(part) for part in error["loc"]) or "diagnosis"
        problems.append(f"{where}: {error['msg']}")
    return problems


def _grounding_problems(diagnosis: Diagnosis, facts: RunFacts) -> list[str]:
    problems = [
        f"evidence[{i}].tool_call_id {_quote(item.tool_call_id)} is not a tool call of this run"
        for i, item in enumerate(diagnosis.evidence)
        if item.tool_call_id not in facts.tool_call_ids
    ]
    if diagnosis.transaction_id.lower() != facts.transaction_id.lower():
        problems.append(
            f"transaction_id {_quote(diagnosis.transaction_id)} is not the payment asked about "
            f"({_quote(facts.transaction_id)})"
        )
    return problems + _proposal_problems(diagnosis, facts)


def _proposal_problems(diagnosis: Diagnosis, facts: RunFacts) -> list[str]:
    """A proposal comes only from this run, only with a reversal diagnosis, and is never hidden."""
    problems = []
    proposal = diagnosis.proposal_id
    if proposal is not None and proposal not in facts.proposal_ids:
        problems.append(f"proposal_id {_quote(proposal)} was not made in this run")
    if proposal is not None and diagnosis.classification is not REVERSAL:
        problems.append(f"proposal_id goes only with {REVERSAL.value}")
    made = sorted(facts.proposal_ids)
    if made and proposal not in facts.proposal_ids:
        problems.append(
            f"this run proposed a reversal on review case {made[0]}; proposal_id must name it"
        )
    return problems


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _quote(value: str) -> str:
    """A value from the model, quoted short enough to put in feedback and summaries."""
    return repr(_clip(value, QUOTE_MAX_LENGTH))


def needs_human_review(
    transaction_id: str, reason: str, *, proposal_id: str | None = None
) -> Diagnosis:
    # The fallback must not fail, so text that may come from the model is clipped to fit.
    summary = f"No diagnosis backed by this run's tool calls: {_clip(reason, REASON_MAX_LENGTH)}"
    action = "Investigate the payment's case file in PayFlow."
    if proposal_id is not None:
        # A proposal the run made stays visible even when its diagnosis could not be accepted.
        case = _clip(proposal_id, ID_MAX_LENGTH)
        summary += f" A reversal proposal on review case {case} awaits approval in PayFlow."
        action = (
            f"Investigate the case file, then approve or reject the reversal proposal on review"
            f" case {case} in PayFlow."
        )
    return Diagnosis(
        transaction_id=_clip(transaction_id, ID_MAX_LENGTH),
        classification=Classification.NEEDS_HUMAN_REVIEW,
        summary=summary,
        recommended_action=action,
        proposal_id=_clip(proposal_id, ID_MAX_LENGTH) if proposal_id else None,
        confidence=0.0,
    )


@dataclass(frozen=True)
class SettledDiagnosis:
    diagnosis: Diagnosis
    attempts: int
    rejections: tuple[str, ...] = field(default=())

    @property
    def fell_back(self) -> bool:
        return self.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW and bool(
            self.rejections
        )


def settle_diagnosis(
    first: RawAnswer,
    facts: RunFacts,
    ask_again: Callable[[str], RawAnswer | None],
) -> SettledDiagnosis:
    """Accept the answer, or retry once with the rejection, then fall back to human review.

    `ask_again` gets the rejection feedback and returns the model's second answer, or None
    when the run can't ask again (for example, its budget is spent).
    """
    try:
        return SettledDiagnosis(check_diagnosis(first, facts), attempts=1)
    except DiagnosisRejectedError as rejection:
        first_rejection = rejection
    feedback = first_rejection.feedback()
    second = ask_again(feedback)
    if second is None:
        return _fallback(facts, first_rejection, attempts=1, rejections=(feedback,))
    try:
        return SettledDiagnosis(check_diagnosis(second, facts), 2, (feedback,))
    except DiagnosisRejectedError as second_rejection:
        rejections = (feedback, second_rejection.feedback())
        return _fallback(facts, second_rejection, attempts=2, rejections=rejections)


def _fallback(
    facts: RunFacts,
    last: DiagnosisRejectedError,
    *,
    attempts: int,
    rejections: tuple[str, ...],
) -> SettledDiagnosis:
    reason = f"the answer was rejected ({last.problems[0]})"
    proposal = min(facts.proposal_ids) if facts.proposal_ids else None
    fallback = needs_human_review(facts.transaction_id, reason, proposal_id=proposal)
    return SettledDiagnosis(fallback, attempts, rejections)
