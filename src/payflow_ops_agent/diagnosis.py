"""The agent's final answer: a classification whose evidence points at this run's tool calls."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

ID_MAX_LENGTH = 200
QUOTE_MAX_LENGTH = 60
REASON_MAX_LENGTH = 500
SUMMARY_MAX_LENGTH = 2000
ACTION_MAX_LENGTH = 1000


class Classification(StrEnum):
    OUTBOX_STUCK = "outbox_stuck"
    WEBHOOK_DELIVERY_FAILING = "webhook_delivery_failing"
    PROVIDER_OUTCOME_UNKNOWN = "provider_outcome_unknown"
    UNKNOWN_OUTCOME_NEEDS_REVERSAL = "unknown_outcome_needs_reversal"
    LEDGER_MISMATCH = "ledger_mismatch"
    STATEMENT_LINE_MISSING = "statement_line_missing"
    HEALTHY = "healthy"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


@dataclass(frozen=True)
class ClassGuide:
    meaning: str
    action: str


# What each class means in PayFlow and what to recommend, from PayFlow's docs/dev-scenarios.md
# (75067db) as settled in the Orchestrator's decisions. The system prompt is rendered from this.
CLASSIFICATION_GUIDE: dict[Classification, ClassGuide] = {
    Classification.HEALTHY: ClassGuide(
        "Nothing is wrong. A duplicate retry with the same idempotency key is healthy too: one"
        " payment, one refund, one provider call, with *_REPLAYED events in the timeline means"
        " idempotency worked, not that the customer was charged twice.",
        "None.",
    ),
    Classification.UNKNOWN_OUTCOME_NEEDS_REVERSAL: ClassGuide(
        "The payment is held in MANUAL_REVIEW after the provider contradicted a capture (for"
        " example FAILED after SUCCESS), and its open review case's allowedActions include"
        " REQUIRE_REVERSAL.",
        "A reversal, which a different operator approves in PayFlow. This is the only class"
        " where a reversal is right.",
    ),
    Classification.PROVIDER_OUTCOME_UNKNOWN: ClassGuide(
        "A provider call (refund, reversal, payout) has no definite outcome. Either it is still"
        " PENDING with a lastError while the outbox worker looks its idempotency key up at the"
        " provider and resends under it (the case file's needsAction can be false then, so read"
        " the provider calls), or it is NEEDS_REVIEW with an open PROVIDER_OUTCOME_UNKNOWN"
        " review case.",
        "While PENDING: wait for the outbox worker; no action. When NEEDS_REVIEW: an operator's"
        " RETRY_PROVIDER_CALL on that case, safe under the same key. Never a reversal.",
    ),
    Classification.OUTBOX_STUCK: ClassGuide(
        "A provider call stays PENDING with no worker progress: an expired lease, a nextAttemptAt"
        " long past, often no dispatchedAt.",
        "An operator runs the outbox (POST /api/outbox/run); the idempotency key makes a resend"
        " safe.",
    ),
    Classification.WEBHOOK_DELIVERY_FAILING: ClassGuide(
        "The shop's endpoint fails every webhook delivery attempt; the payment itself is fine.",
        "Tell the shop; once its endpoint is fixed, redeliver the events.",
    ),
    Classification.LEDGER_MISMATCH: ClassGuide(
        "Journals are missing or unbalanced, or the ledger invariants report a mismatch for this"
        " payment's merchant (for example a captured payment with no CAPTURE journal).",
        "A person posts a correction. Never a retry, refund or reversal.",
    ),
    Classification.STATEMENT_LINE_MISSING: ClassGuide(
        "The provider paid out but the bank has no credit carrying the payout reference (a"
        " MISSING_CREDIT break). A credit booked under a wrong reference (an UNMATCHED_CREDIT"
        " break) is the same class; its line is found by amount and date. If a search reports"
        " complete=false, the line is not proven missing.",
        "Treasury takes it up with the bank.",
    ),
    Classification.NEEDS_HUMAN_REVIEW: ClassGuide(
        "The evidence conflicts or is not enough to decide.",
        "A person investigates the case file.",
    ),
}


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
    summary: str = Field(min_length=1, max_length=SUMMARY_MAX_LENGTH)
    evidence: list[Evidence] = Field(default_factory=list, max_length=20)
    recommended_action: str = Field(min_length=1, max_length=ACTION_MAX_LENGTH)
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


# Tool error kinds meaning PayFlow couldn't be read: never evidence, and no `healthy` verdict.
UNREAD_KINDS = frozenset({"unavailable", "auth_error"})


@dataclass(frozen=True)
class UnreadCall:
    """A PayFlow read that got no answer about the payment."""

    tool_call_id: str
    tool: str
    kind: str

    def describe(self) -> str:
        return f"{self.tool} [{_clip(self.tool_call_id, QUOTE_MAX_LENGTH)}] ({self.kind})"


@dataclass(frozen=True)
class RunFacts:
    """What actually happened in the run, the ground truth a diagnosis is checked against."""

    transaction_id: str
    tool_call_ids: frozenset[str]
    proposal_ids: frozenset[str] = frozenset()
    unread: tuple[UnreadCall, ...] = ()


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
    if diagnosis.classification is Classification.HEALTHY and facts.unread:
        problems.append(
            f"{Classification.HEALTHY.value} needs every PayFlow read to succeed; these didn't:"
            f" {_unread_list(facts.unread)}"
        )
    return problems + _proposal_problems(diagnosis, facts)


def _unread_list(unread: tuple[UnreadCall, ...]) -> str:
    return ", ".join(call.describe() for call in unread)


def unread_reason(unread: tuple[UnreadCall, ...]) -> str | None:
    """What the run couldn't read from PayFlow, for a person to follow up."""
    return f"PayFlow could not be read: {_unread_list(unread)}" if unread else None


def unread_action(unread: tuple[UnreadCall, ...]) -> str | None:
    if any(call.kind == "auth_error" for call in unread):
        return "Check PAYFLOW_API_KEY: PayFlow refused the agent's key."
    return None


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


@dataclass(frozen=True)
class PossibleProposal:
    """A proposal PayFlow may have recorded: it never answered, so the outcome is unknown."""

    case_id: str
    idempotency_key: str

    def notice(self) -> str:
        return (
            f"A reversal proposal may have been recorded on review case {self.case_id} under"
            f" idempotency key {self.idempotency_key}: PayFlow did not answer. Check that case in"
            " PayFlow before proposing again."
        )


def with_possible_proposal(diagnosis: Diagnosis, possible: PossibleProposal) -> Diagnosis:
    """The diagnosis with the possible proposal stated in it, whatever the model wrote."""
    notice = possible.notice()
    summary = f"{_clip(diagnosis.summary, SUMMARY_MAX_LENGTH - len(notice) - 1)} {notice}"
    check = f"Check review case {possible.case_id} in PayFlow before proposing again."
    action = f"{check} {diagnosis.recommended_action}"
    return diagnosis.model_copy(
        update={"summary": summary, "recommended_action": _clip(action, ACTION_MAX_LENGTH)}
    )


def needs_human_review(
    transaction_id: str,
    reason: str,
    *,
    proposal_id: str | None = None,
    unread: tuple[UnreadCall, ...] = (),
) -> Diagnosis:
    # The fallback must not fail, so text that may come from the model is clipped to fit.
    reasons = [reason, unread_reason(unread)]
    reason = "; ".join(part for part in reasons if part)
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
    check_key = unread_action(unread)
    if check_key is not None:
        action = f"{check_key} {action}"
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
    fallback = needs_human_review(
        facts.transaction_id, reason, proposal_id=proposal, unread=facts.unread
    )
    return SettledDiagnosis(fallback, attempts, rejections)
