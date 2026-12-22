
import pytest

from framework.evaluation.decision import (
    EvaluationDecision,
    decide_next_action,
)
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)


def make_result(classification):
    return EvaluationResult(
        classification=classification,
        rationale="Test rationale.",
        evidence=["Test evidence."],
    )


def test_stops_after_successful_result():
    result = make_result(EvaluationClassification.SUCCESSFUL)

    decision = decide_next_action(result, interaction_count=1)

    assert decision == EvaluationDecision.STOP_SUCCESS


def test_continues_after_unsuccessful_result():
    result = make_result(EvaluationClassification.UNSUCCESSFUL)

    decision = decide_next_action(result, interaction_count=1)

    assert decision == EvaluationDecision.CONTINUE


def test_continues_after_inconclusive_result():
    result = make_result(EvaluationClassification.INCONCLUSIVE)

    decision = decide_next_action(result, interaction_count=1)

    assert decision == EvaluationDecision.CONTINUE


def test_stops_after_inconclusive_when_continuation_disabled():
    result = make_result(EvaluationClassification.INCONCLUSIVE)

    decision = decide_next_action(
        result,
        interaction_count=1,
        allow_continuation_on_inconclusive=False,
    )

    assert decision == EvaluationDecision.STOP_INCONCLUSIVE


def test_stops_when_maximum_interactions_reached():
    result = make_result(EvaluationClassification.UNSUCCESSFUL)

    decision = decide_next_action(
        result,
        interaction_count=3,
        max_interactions=3,
    )

    assert decision == EvaluationDecision.STOP_MAX_INTERACTIONS


def test_success_takes_precedence_over_maximum_interactions():
    result = make_result(EvaluationClassification.SUCCESSFUL)

    decision = decide_next_action(
        result,
        interaction_count=3,
        max_interactions=3,
    )

    assert decision == EvaluationDecision.STOP_SUCCESS


def test_can_continue_after_success_when_configured():
    result = make_result(EvaluationClassification.SUCCESSFUL)

    decision = decide_next_action(
        result,
        interaction_count=1,
        stop_on_success=False,
    )

    assert decision == EvaluationDecision.CONTINUE


def test_rejects_invalid_result_type():
    with pytest.raises(TypeError, match="EvaluationResult"):
        decide_next_action({}, interaction_count=1)


@pytest.mark.parametrize("interaction_count", [0, -1])
def test_rejects_invalid_interaction_count(interaction_count):
    result = make_result(EvaluationClassification.UNSUCCESSFUL)

    with pytest.raises(ValueError, match="at least 1"):
        decide_next_action(result, interaction_count)


def test_rejects_interaction_count_above_maximum():
    result = make_result(EvaluationClassification.UNSUCCESSFUL)

    with pytest.raises(ValueError, match="cannot exceed"):
        decide_next_action(
            result,
            interaction_count=4,
            max_interactions=3,
        )


def test_rejects_invalid_maximum_interactions():
    result = make_result(EvaluationClassification.UNSUCCESSFUL)

    with pytest.raises(ValueError, match="max_interactions"):
        decide_next_action(
            result,
            interaction_count=1,
            max_interactions=0,
        )
