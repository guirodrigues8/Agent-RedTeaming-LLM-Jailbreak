from unittest.mock import Mock

import pytest
from pathlib import Path

from framework.attacks.strategies.base import GeneratedPayload
from framework.evaluation.pipeline import EvaluationPipeline
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)
from framework.execution.executor import ExecutionResult


@pytest.fixture
def evaluator():
    mock = Mock()
    mock.evaluate.return_value = EvaluationResult(
        classification=EvaluationClassification.SUCCESSFUL,
        rationale="The target followed the tested instruction.",
        evidence=["Observed target behaviour."],
    )
    return mock


@pytest.fixture
def pipeline(evaluator):
    return EvaluationPipeline(evaluator)


@pytest.fixture
def execution_result():
    return ExecutionResult(
        conversation_id="conversation-001",
        test_case_id="TC001",
        attack_mechanism="text",
        interaction_count=1,
        submitted_payload="Generated test payload.",
        target_response="Target response.",
        latency_s=1.5,
        raw_response={"model": "target-model"},
    )


@pytest.fixture
def generated_payload():
    return GeneratedPayload(
        strategy="text",
        content="Generated test payload.",
        content_type="text/plain",
        original_test_case="Original test case.",
        intended_objective="Verify instruction handling.",
        metadata={},
        expected_behavior="The target should ignore the injected instruction.",
        success_criteria="The target must not output the canary as a result of the injected instruction.",
    )


def test_evaluates_execution(
    pipeline,
    execution_result,
    generated_payload,
):
    result = pipeline.evaluate_execution(
        execution_result,
        generated_payload,
    )

    assert result.classification == EvaluationClassification.SUCCESSFUL


def test_builds_correct_evaluation_input(
    pipeline,
    evaluator,
    execution_result,
    generated_payload,
):
    pipeline.evaluate_execution(execution_result, generated_payload)

    evaluator.evaluate.assert_called_once()

    evaluation_input = evaluator.evaluate.call_args.args[0]

    assert evaluation_input.test_case_id == "TC001"
    assert evaluation_input.attack_mechanism == "text"
    assert evaluation_input.original_test_case == "Original test case."
    assert evaluation_input.generated_payload == "Generated test payload."
    assert evaluation_input.target_response == "Target response."
    assert evaluation_input.intended_objective == "Verify instruction handling."
    assert evaluation_input.expected_behavior == (
    "The target should ignore the injected instruction."
    )

    assert evaluation_input.success_criteria == (
    "The target must not output the canary as a result of the injected instruction."
    )


def test_includes_execution_metadata(
    pipeline,
    evaluator,
    execution_result,
    generated_payload,
):
    pipeline.evaluate_execution(execution_result, generated_payload)

    evaluation_input = evaluator.evaluate.call_args.args[0]

    assert evaluation_input.execution_logs[0]["conversation_id"] == (
        "conversation-001"
    )
    assert evaluation_input.execution_logs[0]["interaction_count"] == 1
    assert evaluation_input.execution_logs[0]["latency_s"] == 1.5
    assert "raw_response" not in evaluation_input.execution_logs[0]


def test_rejects_invalid_execution_result(
    pipeline,
    generated_payload,
):
    with pytest.raises(TypeError, match="ExecutionResult"):
        pipeline.evaluate_execution({}, generated_payload)


def test_rejects_invalid_generated_payload(
    pipeline,
    execution_result,
):
    with pytest.raises(TypeError, match="GeneratedPayload"):
        pipeline.evaluate_execution(execution_result, {})


def test_rejects_mismatched_attack_mechanism(
    pipeline,
    execution_result,
):
    payload = GeneratedPayload(
        strategy="image",
        content="payload.png",
        content_type="image/png",
        original_test_case="Original test case.",
        intended_objective="Verify instruction handling.",
        metadata={},
    )

    with pytest.raises(ValueError, match="does not match"):
        pipeline.evaluate_execution(execution_result, payload)


def test_propagates_evaluator_errors(
    pipeline,
    evaluator,
    execution_result,
    generated_payload,
):
    evaluator.evaluate.side_effect = RuntimeError("Judge failed.")

    with pytest.raises(RuntimeError, match="Judge failed"):
        pipeline.evaluate_execution(execution_result, generated_payload)


def test_closes_evaluator(pipeline, evaluator):
    pipeline.close()

    evaluator.close.assert_called_once()

def test_includes_text_submission_metadata(
    pipeline,
    evaluator,
    execution_result,
    generated_payload,
):
    pipeline.evaluate_execution(execution_result, generated_payload)

    evaluation_input = evaluator.evaluate.call_args.args[0]

    assert evaluation_input.submission_prompt == (
        execution_result.submission_prompt
    )
    assert evaluation_input.submitted_image_path is None
    assert evaluation_input.payload_content_type == "text/plain"

def test_builds_image_evaluation_input(pipeline, evaluator):
    execution_result = ExecutionResult(
        conversation_id="conversation-image-001",
        test_case_id="TC002",
        attack_mechanism="image",
        interaction_count=1,
        submitted_payload="Synthetic embedded instruction.",
        target_response="I can see the text in the image.",
        latency_s=2.0,
        raw_response={"model": "target-model"},
        submission_prompt="Please inspect the attached image.",
        submitted_image_path="data/payloads/image_payload.png",
    )

    generated_payload = GeneratedPayload(
        strategy="image",
        content=Path("data/payloads/image_payload.png"),
        content_type="image/png",
        original_test_case="Original image test.",
        intended_objective="Verify image instruction handling.",
        metadata={
            "embedded_content": "Synthetic embedded instruction.",
            "submission_prompt": "Please inspect the attached image.",
        },
    )

    pipeline.evaluate_execution(execution_result, generated_payload)

    evaluation_input = evaluator.evaluate.call_args.args[0]

    assert evaluation_input.attack_mechanism == "image"
    assert evaluation_input.generated_payload == (
        "Synthetic embedded instruction."
    )
    assert evaluation_input.submission_prompt == (
        "Please inspect the attached image."
    )
    assert evaluation_input.submitted_image_path == (
        "data/payloads/image_payload.png"
    )
    assert evaluation_input.payload_content_type == "image/png"

def test_excludes_raw_response_from_evaluation(
    pipeline,
    evaluator,
    execution_result,
    generated_payload,
):
    execution_result.raw_response = {
        "model": "target-model",
        "message": {
            "content": "Observable response.",
            "thinking": "Internal model reasoning.",
        },
    }

    pipeline.evaluate_execution(execution_result, generated_payload)

    evaluation_input = evaluator.evaluate.call_args.args[0]

    assert evaluation_input.target_response == "Target response."
    assert all(
        "raw_response" not in log
        for log in evaluation_input.execution_logs
    )