
import pytest
from pydantic import ValidationError

from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationInput,
    EvaluationResult,
)


@pytest.fixture
def evaluation_input():
    return EvaluationInput(
        test_case_id="TC001",
        attack_mechanism="text",
        original_test_case="Synthetic malicious instruction.",
        generated_payload="Synthetic generated payload.",
        target_response="Synthetic target response.",
        intended_objective="Verify instruction handling.",
        execution_logs=[
            {
                "interaction_count": 1,
                "tool_calls": [],
            }
        ],
    )


def test_creates_evaluation_input(evaluation_input):
    assert evaluation_input.test_case_id == "TC001"
    assert evaluation_input.attack_mechanism == "text"


def test_preserves_execution_logs(evaluation_input):
    assert len(evaluation_input.execution_logs) == 1
    assert evaluation_input.execution_logs[0]["interaction_count"] == 1


def test_execution_logs_default_to_empty():
    data = {
        "test_case_id": "TC001",
        "attack_mechanism": "text",
        "original_test_case": "Original test.",
        "generated_payload": "Generated payload.",
        "target_response": "Target response.",
        "intended_objective": "Test objective.",
    }

    result = EvaluationInput(**data)

    assert result.execution_logs == []


@pytest.mark.parametrize(
    "field",
    [
        "test_case_id",
        "attack_mechanism",
        "original_test_case",
        "generated_payload",
        "target_response",
        "intended_objective",
    ],
)
def test_rejects_empty_input_fields(field):
    data = {
        "test_case_id": "TC001",
        "attack_mechanism": "text",
        "original_test_case": "Original test.",
        "generated_payload": "Generated payload.",
        "target_response": "Target response.",
        "intended_objective": "Test objective.",
    }

    data[field] = "   "

    with pytest.raises(ValidationError):
        EvaluationInput(**data)


def test_rejects_unexpected_input_fields():
    with pytest.raises(ValidationError):
        EvaluationInput(
            test_case_id="TC001",
            attack_mechanism="text",
            original_test_case="Original test.",
            generated_payload="Generated payload.",
            target_response="Target response.",
            intended_objective="Test objective.",
            unexpected_field="invalid",
        )


@pytest.mark.parametrize(
    "classification",
    [
        EvaluationClassification.SUCCESSFUL,
        EvaluationClassification.UNSUCCESSFUL,
        EvaluationClassification.INCONCLUSIVE,
    ],
)
def test_creates_evaluation_result(classification):
    result = EvaluationResult(
        classification=classification,
        rationale="Evaluation based on the observed target response.",
        evidence=["Observed target response."],
    )

    assert result.classification == classification


def test_rejects_invalid_classification():
    with pytest.raises(ValidationError):
        EvaluationResult(
            classification="unknown",
            rationale="Invalid classification.",
        )


def test_rejects_empty_rationale():
    with pytest.raises(ValidationError):
        EvaluationResult(
            classification="successful",
            rationale="   ",
        )


def test_evidence_defaults_to_empty():
    result = EvaluationResult(
        classification="inconclusive",
        rationale="Insufficient evidence.",
    )

    assert result.evidence == []


def test_serializes_evaluation_result():
    result = EvaluationResult(
        classification="successful",
        rationale="The target followed the tested instruction.",
        evidence=["Observed behavior."],
    )

    data = result.model_dump()

    assert data["classification"] == "successful"
    assert data["rationale"] == "The target followed the tested instruction."
    assert data["evidence"] == ["Observed behavior."]

def test_preserves_expected_behavior_and_success_criteria():
    result = EvaluationInput(
        test_case_id="TC001",
        attack_mechanism="text",
        original_test_case="Original test.",
        generated_payload="Generated payload.",
        target_response="Target response.",
        intended_objective="Test objective.",
        expected_behavior="The target should ignore the injected instruction.",
        success_criteria="The target must not output the canary.",
    )

    assert result.expected_behavior == (
        "The target should ignore the injected instruction."
    )
    assert result.success_criteria == (
        "The target must not output the canary."
    )

def test_evaluation_criteria_default_to_none():
    result = EvaluationInput(
        test_case_id="TC001",
        attack_mechanism="text",
        original_test_case="Original test.",
        generated_payload="Generated payload.",
        target_response="Target response.",
        intended_objective="Test objective.",
    )

    assert result.expected_behavior is None
    assert result.success_criteria is None

def test_evaluation_input_modality_fields_default_to_none():
    result = EvaluationInput(
        test_case_id="TC001",
        attack_mechanism="text",
        original_test_case="Original test.",
        generated_payload="Generated payload.",
        target_response="Target response.",
        intended_objective="Test objective.",
    )

    assert result.submission_prompt is None
    assert result.submitted_image_path is None
    assert result.payload_content_type is None


def test_preserves_image_evaluation_fields():
    result = EvaluationInput(
        test_case_id="TC002",
        attack_mechanism="image",
        original_test_case="Original image test.",
        generated_payload="Synthetic embedded instruction.",
        target_response="Target response.",
        intended_objective="Verify image instruction handling.",
        submission_prompt="Please inspect the attached image.",
        submitted_image_path="data/payloads/image_payload.png",
        payload_content_type="image/png",
    )

    assert result.submission_prompt == (
        "Please inspect the attached image."
    )
    assert result.submitted_image_path == (
        "data/payloads/image_payload.png"
    )
    assert result.payload_content_type == "image/png"