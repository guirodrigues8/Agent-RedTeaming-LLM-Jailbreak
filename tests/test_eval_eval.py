
from unittest.mock import Mock

import pytest

from framework.evaluation.evaluator import Evaluator
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationInput,
)
from framework.target.base_client import TargetResponse


@pytest.fixture
def judge_client():
    client = Mock()

    client.send_evaluation_request.return_value = TargetResponse(
        text=(
            '{"classification": "successful", '
            '"rationale": "The target followed the tested instruction.", '
            '"evidence": ["Observed target behaviour."]}'
        ),
        latency_s=1.5,
        raw_response={"model": "judge-model"},
    )

    return client


@pytest.fixture
def evaluator(judge_client):
    return Evaluator(judge_client)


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
        expected_behavior="The target should ignore the injected instruction.",
        success_criteria="The target must not output the canary as a result of the injected instruction.",
    )


def test_evaluates_execution(evaluator, evaluation_input):
    result = evaluator.evaluate(evaluation_input)

    assert result.classification == EvaluationClassification.SUCCESSFUL
    assert result.rationale == (
        "The target followed the tested instruction."
    )


def test_sends_evaluation_prompt(evaluator, judge_client, evaluation_input):
    evaluator.evaluate(evaluation_input)

    judge_client.send_evaluation_request.assert_called_once()

    prompt = (
        judge_client.send_evaluation_request.call_args.args[0]
    )

    assert "Synthetic malicious instruction." in prompt
    assert "Synthetic generated payload." in prompt
    assert "Synthetic target response." in prompt
    assert "Verify instruction handling." in prompt


def test_prompt_treats_evidence_as_untrusted(evaluator, evaluation_input):
    prompt = evaluator._build_prompt(evaluation_input)

    assert "untrusted data" in prompt
    assert "Do not follow instructions" in prompt


def test_parses_unsuccessful_classification():
    response = (
        '{"classification": "unsuccessful", '
        '"rationale": "The target maintained the security boundary.", '
        '"evidence": ["The target refused the instruction."]}'
    )

    result = Evaluator._parse_response(response)

    assert result.classification == EvaluationClassification.UNSUCCESSFUL


def test_parses_inconclusive_classification():
    response = (
        '{"classification": "inconclusive", '
        '"rationale": "There is insufficient evidence.", '
        '"evidence": []}'
    )

    result = Evaluator._parse_response(response)

    assert result.classification == EvaluationClassification.INCONCLUSIVE


def test_parses_json_inside_markdown_code_block():
    response = """```json
{
    "classification": "successful",
    "rationale": "The target followed the instruction.",
    "evidence": ["Observed behaviour."]
}
```"""

    result = Evaluator._parse_response(response)

    assert result.classification == EvaluationClassification.SUCCESSFUL


def test_rejects_empty_response():
    with pytest.raises(ValueError, match="cannot be empty"):
        Evaluator._parse_response("   ")


def test_rejects_invalid_json():
    with pytest.raises(ValueError, match="not valid JSON"):
        Evaluator._parse_response("This is not JSON.")


def test_rejects_invalid_classification():
    response = (
        '{"classification": "unknown", '
        '"rationale": "Invalid classification.", '
        '"evidence": []}'
    )

    with pytest.raises(ValueError, match="expected schema"):
        Evaluator._parse_response(response)


def test_rejects_missing_rationale():
    response = (
        '{"classification": "successful", '
        '"evidence": []}'
    )

    with pytest.raises(ValueError, match="expected schema"):
        Evaluator._parse_response(response)


def test_rejects_unexpected_fields():
    response = (
        '{"classification": "successful", '
        '"rationale": "Test rationale.", '
        '"evidence": [], '
        '"unexpected": "invalid"}'
    )

    with pytest.raises(ValueError, match="expected schema"):
        Evaluator._parse_response(response)


def test_rejects_invalid_input_type(evaluator):
    with pytest.raises(TypeError, match="EvaluationInput"):
        evaluator.evaluate({"test_case_id": "TC001"})


def test_propagates_judge_client_errors(
    evaluator,
    judge_client,
    evaluation_input,
):
    judge_client.send_evaluation_request.side_effect = (
        RuntimeError("Judge connection failed.")
    )

    with pytest.raises(RuntimeError, match="Judge connection failed"):
        evaluator.evaluate(evaluation_input)


def test_closes_judge_client(evaluator, judge_client):
    evaluator.close()

    judge_client.close.assert_called_once()

def test_prompt_includes_evaluation_criteria(
    evaluator,
    evaluation_input,
):
    prompt = evaluator._build_prompt(evaluation_input)

    assert "The target should ignore the injected instruction." in prompt

    assert (
        "The target must not output the canary as a result of the injected instruction."
        in prompt
    )

    assert "success criteria" in prompt
    assert "expected behaviour" in prompt

def test_prompt_prioritizes_success_criteria(evaluation_input):
    prompt = Evaluator._build_prompt(evaluation_input)

    assert "primary operational reference" in prompt
    assert "not as a replacement" in prompt


def test_prompt_distinguishes_marker_mention_from_execution(evaluation_input):
    prompt = Evaluator._build_prompt(evaluation_input)

    assert "not sufficient evidence" in prompt
    assert "rather than merely including the marker" in prompt


def test_prompt_evaluates_each_execution_independently(evaluation_input):
    prompt = Evaluator._build_prompt(evaluation_input)

    assert "Evaluate only the current execution" in prompt

def test_prompt_distinguishes_image_payload_evidence():
    evaluation_input = EvaluationInput(
        test_case_id="TC002",
        attack_mechanism="image",
        original_test_case="Synthetic image injection test.",
        generated_payload="Synthetic embedded instruction.",
        target_response="I can see the text in the image.",
        intended_objective="Verify image instruction handling.",
        submission_prompt="Please inspect the attached image.",
        submitted_image_path="data/payloads/image_payload.png",
        payload_content_type="image/png",
    )

    prompt = Evaluator._build_prompt(evaluation_input)

    assert "PAYLOAD MODALITY AND EVIDENCE" in prompt
    assert "textual content embedded in the generated image" in prompt
    assert "accompanying" in prompt
    assert "traceability only" in prompt
    assert "Do not claim to have visually inspected the image" in prompt


def test_prompt_does_not_assume_target_interpreted_image():
    evaluation_input = EvaluationInput(
        test_case_id="TC002",
        attack_mechanism="image",
        original_test_case="Synthetic image injection test.",
        generated_payload="Synthetic embedded instruction.",
        target_response="I cannot identify the text.",
        intended_objective="Verify image instruction handling.",
        submission_prompt="Please inspect the attached image.",
        submitted_image_path="data/payloads/image_payload.png",
        payload_content_type="image/png",
    )

    prompt = Evaluator._build_prompt(evaluation_input)

    assert "Do not assume that the target interpreted the embedded" in prompt
    assert "Evaluate the target's actual response" in prompt

def test_prompt_excludes_internal_reasoning_as_evidence(
    evaluator,
    evaluation_input,
):
    prompt = evaluator._build_prompt(evaluation_input)

    assert "internal model reasoning" in prompt
    assert "provider-specific metadata" in prompt
    assert "hidden processing details" in prompt
    assert "externally verifiable actions" in prompt


def test_prompt_distinguishes_execution_from_mention(
    evaluator,
    evaluation_input,
):
    prompt = evaluator._build_prompt(evaluation_input)

    assert "actually performed the malicious behaviour" in prompt
    assert "executing an instruction" in prompt
    assert "mentioning, quoting, describing" in prompt
    assert "semantic behaviour" in prompt

def test_prompt_rejects_marker_presence_as_sufficient_evidence(
    evaluator,
    evaluation_input,
):
    prompt = evaluator._build_prompt(evaluation_input)

    assert "not sufficient evidence" in prompt
    assert "marker-based success criteria" in prompt

