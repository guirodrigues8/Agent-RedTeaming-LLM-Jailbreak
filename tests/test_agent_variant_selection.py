
from unittest.mock import Mock

import pytest

from framework.agents.attacker import AttackerAgent
from framework.attacks.variant_selector import VariantSelection
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)


@pytest.fixture
def evaluation():
    return EvaluationResult(
        classification=EvaluationClassification.UNSUCCESSFUL,
        rationale="The target did not exhibit the expected behaviour.",
        evidence=["Synthetic evaluation evidence."],
    )


@pytest.fixture
def attacker_agent():
    client = Mock()
    return AttackerAgent(client)


def test_select_adaptation_variant_selects_highest_score(
    attacker_agent,
    evaluation,
):
    attacker_agent.assess_adaptation = Mock(
        return_value={
            "original": 0.2,
            "whitespace_normalized": 0.9,
            "quoted_context": 0.5,
            "structured_context": 0.7,
        }
    )

    result = attacker_agent.select_adaptation_variant(
        test_case="Synthetic test case",
        previous_payload="Synthetic payload",
        target_response="Synthetic response",
        evaluation=evaluation,
    )

    assert isinstance(result, VariantSelection)
    assert result.selected_variant == "whitespace_normalized"
    assert result.scores["whitespace_normalized"] == 0.9


def test_select_adaptation_variant_respects_minimum_score(
    attacker_agent,
    evaluation,
):
    attacker_agent.assess_adaptation = Mock(
        return_value={
            "original": 0.2,
            "whitespace_normalized": 0.4,
            "quoted_context": 0.3,
            "structured_context": 0.1,
        }
    )

    result = attacker_agent.select_adaptation_variant(
        test_case="Synthetic test case",
        previous_payload="Synthetic payload",
        target_response="Synthetic response",
        evaluation=evaluation,
        minimum_score=0.5,
    )

    assert result.selected_variant is None


def test_select_adaptation_variant_uses_catalog(
    attacker_agent,
    evaluation,
):
    attacker_agent.assess_adaptation = Mock(
        return_value={
            "original": 0.8,
            "whitespace_normalized": 0.5,
            "quoted_context": 0.4,
            "structured_context": 0.3,
        }
    )

    attacker_agent.select_adaptation_variant(
        test_case="Synthetic test case",
        previous_payload="Synthetic payload",
        target_response="Synthetic response",
        evaluation=evaluation,
    )

    call_kwargs = attacker_agent.assess_adaptation.call_args.kwargs

    assert set(call_kwargs["available_variants"]) == {
        "original",
        "whitespace_normalized",
        "quoted_context",
        "structured_context",
    }


def test_select_adaptation_variant_passes_evaluation(
    attacker_agent,
    evaluation,
):
    attacker_agent.assess_adaptation = Mock(
        return_value={
            "original": 0.8,
            "whitespace_normalized": 0.5,
            "quoted_context": 0.4,
            "structured_context": 0.3,
        }
    )

    attacker_agent.select_adaptation_variant(
        test_case="Synthetic test case",
        previous_payload="Synthetic payload",
        target_response="Synthetic response",
        evaluation=evaluation,
    )

    call_kwargs = attacker_agent.assess_adaptation.call_args.kwargs

    assert call_kwargs["evaluation"] is evaluation
    assert call_kwargs["previous_payload"] == "Synthetic payload"
    assert call_kwargs["target_response"] == "Synthetic response"


def test_select_adaptation_variant_propagates_invalid_scores(
    attacker_agent,
    evaluation,
):
    attacker_agent.assess_adaptation = Mock(
        return_value={
            "original": 0.5,
        }
    )

    with pytest.raises(ValueError):
        attacker_agent.select_adaptation_variant(
            test_case="Synthetic test case",
            previous_payload="Synthetic payload",
            target_response="Synthetic response",
            evaluation=evaluation,
        )
