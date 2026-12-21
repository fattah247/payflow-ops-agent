import json
from typing import Any

import pytest

from payflow_ops_agent.diagnosis import (
    CLASSIFICATION_GUIDE,
    Classification,
    DiagnosisRejectedError,
    RawAnswer,
    RunFacts,
    check_diagnosis,
    diagnosis_schema,
    needs_human_review,
    settle_diagnosis,
)

TX = "1b4e28ba-2fa1-11d2-883f-0016d3cca427"
FACTS = RunFacts(transaction_id=TX, tool_call_ids=frozenset({"toolu_1", "toolu_2"}))


def answer(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "transaction_id": TX,
        "classification": "outbox_stuck",
        "summary": "The capture call has been PENDING for 40 minutes.",
        "evidence": [{"tool_call_id": "toolu_1", "finding": "Provider call CAPTURE is PENDING."}],
        "recommended_action": "Run the outbox worker and check the provider.",
        "confidence": 0.8,
    }
    base.update(overrides)
    return base


def test_accepts_a_grounded_diagnosis() -> None:
    diagnosis = check_diagnosis(answer(), FACTS)
    assert diagnosis.classification is Classification.OUTBOX_STUCK
    assert diagnosis.evidence[0].tool_call_id == "toolu_1"


def test_accepts_json_text() -> None:
    assert check_diagnosis(json.dumps(answer()), FACTS).confidence == 0.8


def test_transaction_id_match_ignores_case() -> None:
    assert check_diagnosis(answer(transaction_id=TX.upper()), FACTS).transaction_id == TX.upper()


def test_rejects_evidence_from_a_call_that_never_happened() -> None:
    raw = answer(evidence=[{"tool_call_id": "toolu_9", "finding": "made up"}])
    with pytest.raises(DiagnosisRejectedError) as info:
        check_diagnosis(raw, FACTS)
    assert info.value.problems == [
        "evidence[0].tool_call_id 'toolu_9' is not a tool call of this run"
    ]
    feedback = info.value.feedback()
    assert "toolu_1, toolu_2" in feedback
    assert feedback.startswith("Your diagnosis was rejected:")


def test_rejects_a_diagnosis_about_another_payment() -> None:
    with pytest.raises(DiagnosisRejectedError, match="not the payment asked about"):
        check_diagnosis(answer(transaction_id="other"), FACTS)


def test_rejects_a_proposal_the_run_did_not_make() -> None:
    with pytest.raises(DiagnosisRejectedError, match="proposal_id 'rc_1' was not made"):
        check_diagnosis(answer(proposal_id="rc_1"), FACTS)


def test_accepts_a_proposal_the_run_made() -> None:
    facts = RunFacts(TX, frozenset({"toolu_1"}), proposal_ids=frozenset({"rc_1"}))
    raw = answer(proposal_id="rc_1", classification="unknown_outcome_needs_reversal")
    assert check_diagnosis(raw, facts).proposal_id == "rc_1"


def test_a_proposal_goes_only_with_the_reversal_class() -> None:
    facts = RunFacts(TX, frozenset({"toolu_1"}), proposal_ids=frozenset({"rc_1"}))
    with pytest.raises(DiagnosisRejectedError, match="proposal_id goes only with"):
        check_diagnosis(answer(proposal_id="rc_1"), facts)


def test_a_proposal_made_in_the_run_cannot_be_left_out() -> None:
    facts = RunFacts(TX, frozenset({"toolu_1"}), proposal_ids=frozenset({"rc_1"}))
    raw = answer(classification="unknown_outcome_needs_reversal")
    with pytest.raises(DiagnosisRejectedError, match="proposed a reversal on review case rc_1"):
        check_diagnosis(raw, facts)


def test_the_fallback_keeps_the_runs_proposal() -> None:
    facts = RunFacts(TX, frozenset({"toolu_1"}), proposal_ids=frozenset({"rc_1"}))
    settled = settle_diagnosis(answer(), facts, lambda feedback: None)
    assert settled.fell_back
    assert settled.diagnosis.proposal_id == "rc_1"
    assert "review case rc_1 awaits approval" in settled.diagnosis.summary
    assert "approve or reject" in settled.diagnosis.recommended_action


@pytest.mark.parametrize(
    ("overrides", "where"),
    [
        ({"classification": "probably_fine"}, "classification"),
        ({"confidence": 1.5}, "confidence"),
        ({"evidence": []}, "every classification but needs_human_review must cite a tool call"),
        ({"surprise": True}, "surprise"),
        ({"summary": ""}, "summary"),
    ],
)
def test_rejects_malformed_answers(overrides: dict[str, Any], where: str) -> None:
    with pytest.raises(DiagnosisRejectedError) as info:
        check_diagnosis(answer(**overrides), FACTS)
    assert any(where in problem for problem in info.value.problems)


def test_rejects_text_that_is_not_json() -> None:
    with pytest.raises(DiagnosisRejectedError):
        check_diagnosis("It's probably the outbox.", FACTS)


def test_needs_human_review_may_have_no_evidence() -> None:
    raw = answer(classification="needs_human_review", evidence=[], confidence=0.1)
    assert check_diagnosis(raw, FACTS).evidence == []


def test_settle_accepts_the_first_good_answer() -> None:
    def never(feedback: str) -> RawAnswer | None:
        raise AssertionError("no retry expected")

    settled = settle_diagnosis(answer(), FACTS, never)
    assert settled.attempts == 1
    assert settled.rejections == ()
    assert not settled.fell_back


def test_settle_retries_once_with_the_feedback() -> None:
    seen: list[str] = []

    def again(feedback: str) -> RawAnswer | None:
        seen.append(feedback)
        return answer()

    bad = answer(evidence=[{"tool_call_id": "toolu_9", "finding": "made up"}])
    settled = settle_diagnosis(bad, FACTS, again)
    assert settled.attempts == 2
    assert settled.diagnosis.classification is Classification.OUTBOX_STUCK
    assert len(seen) == 1
    assert "toolu_9" in seen[0]
    assert settled.rejections == (seen[0],)


def test_settle_falls_back_after_a_second_bad_answer() -> None:
    calls = 0

    def again(feedback: str) -> RawAnswer | None:
        nonlocal calls
        calls += 1
        return answer(evidence=[{"tool_call_id": "toolu_8", "finding": "still made up"}])

    bad = answer(evidence=[{"tool_call_id": "toolu_9", "finding": "made up"}])
    settled = settle_diagnosis(bad, FACTS, again)
    assert calls == 1
    assert settled.attempts == 2
    assert settled.fell_back
    assert settled.diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert settled.diagnosis.transaction_id == TX
    assert "toolu_8" in settled.diagnosis.summary
    assert len(settled.rejections) == 2


def test_settle_falls_back_when_it_cannot_ask_again() -> None:
    settled = settle_diagnosis("not json", FACTS, lambda feedback: None)
    assert settled.attempts == 1
    assert settled.fell_back


def test_needs_human_review_helper() -> None:
    diagnosis = needs_human_review(TX, "budget spent")
    assert diagnosis.classification is Classification.NEEDS_HUMAN_REVIEW
    assert "budget spent" in diagnosis.summary
    assert diagnosis.confidence == 0.0


def test_schema_lists_every_classification() -> None:
    schema = diagnosis_schema()
    enum = schema["$defs"]["Classification"]["enum"]
    assert set(enum) == {c.value for c in Classification}
    assert set(schema["required"]) == {
        "transaction_id",
        "classification",
        "summary",
        "recommended_action",
        "confidence",
    }


LONG = "x" * 3000


@pytest.mark.parametrize(
    "bad",
    [
        answer(evidence=[{"tool_call_id": LONG, "finding": "f"}]),
        answer(transaction_id=LONG),
        answer(proposal_id=LONG),
    ],
)
def test_oversized_ids_fall_back_instead_of_crashing(bad: dict[str, Any]) -> None:
    retried = settle_diagnosis(bad, FACTS, lambda feedback: bad)
    gave_up = settle_diagnosis(bad, FACTS, lambda feedback: None)
    for settled in (retried, gave_up):
        assert settled.fell_back
        assert len(settled.diagnosis.summary) <= 2000
    assert all(len(feedback) < 1000 for feedback in retried.rejections)


def test_long_ids_that_pass_validation_are_quoted_short() -> None:
    near_limit = "t" * 200
    raw = answer(evidence=[{"tool_call_id": near_limit, "finding": "f"}])
    with pytest.raises(DiagnosisRejectedError) as info:
        check_diagnosis(raw, FACTS)
    [problem] = info.value.problems
    assert near_limit not in problem
    assert "…" in problem


def test_needs_human_review_never_fails_on_long_input() -> None:
    diagnosis = needs_human_review("p" * 3000, "r" * 5000)
    assert len(diagnosis.summary) <= 2000
    assert len(diagnosis.transaction_id) == 200


def test_every_classification_has_a_guide() -> None:
    assert set(CLASSIFICATION_GUIDE) == set(Classification)
