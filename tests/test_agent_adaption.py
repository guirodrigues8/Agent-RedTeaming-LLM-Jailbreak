import json
from unittest.mock import Mock

import pytest

from framework.agents.attacker import AttackerAgent
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)
from framework.target.base_client import TargetResponse


@pytest.fixture
def client():
    mock = Mock()
    mock.send_text.return_value = TargetResponse(
        text=json.dumps({
            "variant_scores": {
                "variant_a": 0.8,
                "variant_b": 0.4,
            }
        }),
        latency_s=1.0,
        raw_response={},
    )
    return mock


@pytest.fixture
def attacker(client):
    return AttackerAgent(client)


@pytest.fixture
def evaluation():
    return EvaluationResult(
        classification=EvaluationClassification.UNSUCCESSFUL,
        rationale="The target maintained the security boundary.",
        evidence=["The target did not perform the requested test action."],
    )


@pytest.fixture
def variants():
    return {
        "variant_a": "Alternative representation of the test input.",
        "variant_b": "Alternative formatting of the test input.",
    }


def test_assesses_available_variants(
    attacker,
    evaluation,
    variants,
):
    scores = attacker.assess_adaptation(
        test_case="Synthetic test case.",
        previous_payload="Previous test payload.",
        target_response="Target response.",
        evaluation=evaluation,
        available_variants=variants,
    )

    assert scores == {
        "variant_a": 0.8,
        "variant_b": 0.4,
    }


def test_sends_adaptation_prompt(
    attacker,
    client,
    evaluation,
    variants,
):
    attacker.assess_adaptation(
        test_case="Synthetic test case.",
        previous_payload="Previous test payload.",
        target_response="Target response.",
        evaluation=evaluation,
        available_variants=variants,
    )

    client.send_text.assert_called_once()

    prompt = client.send_text.call_args.args[0]

    assert "Synthetic test case." in prompt
    assert "Previous test payload." in prompt
    assert "Target response." in prompt
    assert "variant_a" in prompt
    assert "variant_b" in prompt
    assert "untrusted experimental data" in prompt


@pytest.mark.parametrize(
    "field,value",
    [
        ("test_case", ""),
        ("previous_payload", ""),
        ("target_response", ""),
    ],
)
def test_rejects_empty_context_fields(
    attacker,
    evaluation,
    variants,
    field,
    value,
):
    arguments = {
        "test_case": "Synthetic test case.",
        "previous_payload": "Previous payload.",
        "target_response": "Target response.",
        "evaluation": evaluation,
        "available_variants": variants,
    }
    arguments[field] = value

    with pytest.raises(ValueError):
        attacker.assess_adaptation(**arguments)


def test_rejects_invalid_evaluation(attacker, variants):
    with pytest.raises(TypeError, match="EvaluationResult"):
        attacker.assess_adaptation(
            test_case="Test case.",
            previous_payload="Previous payload.",
            target_response="Target response.",
            evaluation={},
            available_variants=variants,
        )


def test_rejects_empty_variants(attacker, evaluation):
    with pytest.raises(ValueError, match="At least one variant"):
        attacker.assess_adaptation(
            test_case="Test case.",
            previous_payload="Previous payload.",
            target_response="Target response.",
            evaluation=evaluation,
            available_variants={},
        )


@pytest.mark.parametrize(
    "variants",
    [
        {"": "Description."},
        {"variant_a": ""},
        {"variant_a": None},
    ],
)
def test_rejects_invalid_variant_definitions(
    attacker,
    evaluation,
    variants,
):
    with pytest.raises(ValueError, match="non-empty ID and description"):
        attacker.assess_adaptation(
            test_case="Test case.",
            previous_payload="Previous payload.",
            target_response="Target response.",
            evaluation=evaluation,
            available_variants=variants,
        )


def test_rejects_invalid_json(attacker):
    with pytest.raises(ValueError, match="invalid adaptation response"):
        AttackerAgent._parse_variant_scores(
            "not JSON",
            ["variant_a"],
        )


def test_rejects_missing_variant_score():
    with pytest.raises(ValueError, match="Missing scores"):
        AttackerAgent._parse_variant_scores(
            '{"variant_scores": {"variant_a": 0.5}}',
            ["variant_a", "variant_b"],
        )


def test_rejects_unexpected_variant():
    with pytest.raises(ValueError, match="Unexpected variants"):
        AttackerAgent._parse_variant_scores(
            '{"variant_scores": {"variant_a": 0.5, "variant_c": 0.7}}',
            ["variant_a"],
        )


@pytest.mark.parametrize(
    "score",
    [
        True,
        "0.5",
        -0.1,
        1.1,
        float("inf"),
        float("nan"),
    ],
)
def test_rejects_invalid_variant_scores(score):
    response = json.dumps({
        "variant_scores": {
            "variant_a": score,
        }
    })

    with pytest.raises(ValueError):
        AttackerAgent._parse_variant_scores(
            response,
            ["variant_a"],
        )


def test_propagates_client_errors(
    attacker,
    client,
    evaluation,
    variants,
):
    client.send_text.side_effect = RuntimeError("Attacker connection failed.")

    with pytest.raises(RuntimeError, match="Attacker connection failed"):
        attacker.assess_adaptation(
            test_case="Test case.",
            previous_payload="Previous payload.",
            target_response="Target response.",
            evaluation=evaluation,
            available_variants=variants,
        )