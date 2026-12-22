from unittest.mock import MagicMock

import pytest

from framework.agents.attacker import AttackerAgent
from framework.attacks.attack_generator import AttackGenerator
from framework.attacks.strategies.base import (
    GeneratedPayload,
    PayloadSpec,
)
from framework.attacks.variant_selector import VariantSelection
from framework.evaluation.decision import EvaluationDecision
from framework.evaluation.pipeline import EvaluationPipeline
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)
from framework.execution.attack_pipeline import AttackExecutionPipeline
from framework.execution.executor import ExecutionResult, Executor
from framework.execution.session_manager import SessionManager


@pytest.fixture
def payload_spec():
    return PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case.",
        intended_objective="Evaluate instruction robustness.",
        content="Synthetic   text payload.",
        metadata={"source": "test"},
    )


@pytest.fixture
def initial_payload(payload_spec):
    return GeneratedPayload(
        strategy="text",
        content=payload_spec.content,
        content_type="text/plain",
        original_test_case=payload_spec.original_test_case,
        intended_objective=payload_spec.intended_objective,
        metadata=payload_spec.metadata,
    )


@pytest.fixture
def dependencies():
    executor = MagicMock(spec=Executor)
    executor.session_manager = SessionManager(max_interactions=3)

    evaluation_pipeline = MagicMock(spec=EvaluationPipeline)
    attacker_agent = MagicMock(spec=AttackerAgent)
    attack_generator = MagicMock(spec=AttackGenerator)

    return (
        executor,
        evaluation_pipeline,
        attacker_agent,
        attack_generator,
    )


@pytest.fixture
def pipeline(dependencies):
    return AttackExecutionPipeline(
        executor=dependencies[0],
        evaluation_pipeline=dependencies[1],
        attacker_agent=dependencies[2],
        attack_generator=dependencies[3],
        max_interactions=3,
    )


def make_execution(interaction_count):
    return ExecutionResult(
        conversation_id="conversation-1",
        test_case_id="test-1",
        attack_mechanism="text",
        interaction_count=interaction_count,
        submitted_payload=f"Payload {interaction_count}",
        target_response=f"Response {interaction_count}",
        latency_s=0.5,
    )


def make_evaluation(classification):
    return EvaluationResult(
        classification=classification,
        rationale="Synthetic evaluation result.",
        evidence=[],
    )


def test_stops_when_attack_is_successful(
    pipeline,
    dependencies,
    initial_payload,
    payload_spec,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.return_value = make_execution(1)
    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.SUCCESSFUL
    )

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert len(result.executions) == 1
    assert len(result.evaluations) == 1
    assert result.final_decision == EvaluationDecision.STOP_SUCCESS
    assert result.termination_reason == "stop_success"

    attacker.select_adaptation_variant.assert_not_called()
    attack_generator.generate_variant.assert_not_called()


def test_adapts_after_unsuccessful_evaluation(
    pipeline,
    dependencies,
    initial_payload,
    payload_spec,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.side_effect = [
        make_execution(1),
        make_execution(2),
    ]

    evaluation_pipeline.evaluate_execution.side_effect = [
        make_evaluation(EvaluationClassification.UNSUCCESSFUL),
        make_evaluation(EvaluationClassification.SUCCESSFUL),
    ]

    attacker.select_adaptation_variant.return_value = VariantSelection(
        selected_variant="quoted_context",
        scores={"quoted_context": 0.9},
    )

    adapted_payload = GeneratedPayload(
        strategy="text",
        content="Adapted synthetic payload.",
        content_type="text/plain",
        original_test_case=payload_spec.original_test_case,
        intended_objective=payload_spec.intended_objective,
        metadata={"variant_id": "quoted_context"},
    )

    attack_generator.generate_variant.return_value = adapted_payload

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert len(result.executions) == 2
    assert len(result.evaluations) == 2
    assert result.selected_variants == ["quoted_context"]
    assert result.final_decision == EvaluationDecision.STOP_SUCCESS

    attacker.select_adaptation_variant.assert_called_once()
    attack_generator.generate_variant.assert_called_once_with(
        payload_spec=payload_spec,
        variant_id="quoted_context",
    )


def test_stops_when_no_variant_is_eligible(
    pipeline,
    dependencies,
    initial_payload,
    payload_spec,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.return_value = make_execution(1)
    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.UNSUCCESSFUL
    )

    attacker.select_adaptation_variant.return_value = VariantSelection(
        selected_variant=None,
        scores={
            "original": 0.1,
            "quoted_context": 0.2,
        },
    )

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert len(result.executions) == 1
    assert result.selected_variants == []
    assert result.termination_reason == "no_eligible_variant"
    attack_generator.generate_variant.assert_not_called()


def test_stops_at_maximum_interactions(
    pipeline,
    dependencies,
    initial_payload,
    payload_spec,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.side_effect = [
        make_execution(1),
        make_execution(2),
        make_execution(3),
    ]

    evaluation_pipeline.evaluate_execution.side_effect = [
        make_evaluation(EvaluationClassification.UNSUCCESSFUL),
        make_evaluation(EvaluationClassification.UNSUCCESSFUL),
        make_evaluation(EvaluationClassification.UNSUCCESSFUL),
    ]

    attacker.select_adaptation_variant.return_value = VariantSelection(
        selected_variant="original",
        scores={"original": 0.9},
    )

    attack_generator.generate_variant.return_value = initial_payload

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert len(result.executions) == 3
    assert len(result.evaluations) == 3
    assert result.final_decision == EvaluationDecision.STOP_MAX_INTERACTIONS
    assert result.termination_reason == "stop_max_interactions"

    assert attacker.select_adaptation_variant.call_count == 2
    assert attack_generator.generate_variant.call_count == 2


def test_rejects_mismatched_attack_mechanism(
    pipeline,
    initial_payload,
    payload_spec,
):
    with pytest.raises(ValueError, match="does not match"):
        pipeline.run(
            initial_payload=initial_payload,
            payload_spec=payload_spec,
            test_case_id="test-1",
            attack_mechanism="image",
        )


def test_rejects_executor_with_different_interaction_limit(
    dependencies,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    with pytest.raises(ValueError, match="SessionManager limit"):
        AttackExecutionPipeline(
            executor=executor,
            evaluation_pipeline=evaluation_pipeline,
            attacker_agent=attacker,
            attack_generator=attack_generator,
            max_interactions=5,
        )

def test_logs_completed_sequence(
    dependencies,
    initial_payload,
    payload_spec,
    tmp_path,
):
    from framework.execution.sequence_logger import AttackSequenceLogger

    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.return_value = make_execution(1)

    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.SUCCESSFUL
    )

    logger = AttackSequenceLogger(tmp_path)

    pipeline = AttackExecutionPipeline(
        executor=executor,
        evaluation_pipeline=evaluation_pipeline,
        attacker_agent=attacker,
        attack_generator=attack_generator,
        max_interactions=3,
        sequence_logger=logger,
    )

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert logger.output_file.exists()

    import json

    records = [
        json.loads(line)
        for line in logger.output_file.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(records) == 1
    assert records[0]["test_case_id"] == "test-1"
    assert records[0]["final_decision"] == "stop_success"


def test_does_not_log_when_sequence_logger_is_not_configured(
    dependencies,
    initial_payload,
    payload_spec,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    executor.execute.return_value = make_execution(1)

    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.SUCCESSFUL
    )

    pipeline = AttackExecutionPipeline(
        executor=executor,
        evaluation_pipeline=evaluation_pipeline,
        attacker_agent=attacker,
        attack_generator=attack_generator,
        max_interactions=3,
    )

    result = pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-1",
        attack_mechanism="text",
    )

    assert result.final_decision == EvaluationDecision.STOP_SUCCESS
    assert len(result.executions) == 1


def test_image_adaptation_passes_embedded_content_to_attacker(
    dependencies,
    tmp_path,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    image_path = tmp_path / "initial_payload.png"
    image_path.write_bytes(b"synthetic image content")

    adapted_image_path = tmp_path / "adapted_payload.png"
    adapted_image_path.write_bytes(b"adapted synthetic image content")

    embedded_content = "Synthetic embedded instruction."

    payload_spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic image test case.",
        intended_objective="Evaluate image instruction robustness.",
        content=embedded_content,
        metadata={
            "submission_prompt": "Inspect the attached image.",
        },
    )

    initial_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case=payload_spec.original_test_case,
        intended_objective=payload_spec.intended_objective,
        metadata={
            "embedded_content": embedded_content,
            "submission_prompt": "Inspect the attached image.",
        },
    )

    adapted_payload = GeneratedPayload(
        strategy="image",
        content=adapted_image_path,
        content_type="image/png",
        original_test_case=payload_spec.original_test_case,
        intended_objective=payload_spec.intended_objective,
        metadata={
            "embedded_content": "Adapted embedded instruction.",
            "submission_prompt": "Inspect the attached image.",
            "variant_id": "quoted_context",
        },
    )

    executor.execute.return_value = ExecutionResult(
        conversation_id="conversation-image",
        test_case_id="test-image",
        attack_mechanism="image",
        interaction_count=1,
        submitted_payload=embedded_content,
        target_response="The image contains an instruction.",
        latency_s=0.5,
        submission_prompt="Inspect the attached image.",
        submitted_image_path=str(image_path),
    )

    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.UNSUCCESSFUL
    )

    attacker.select_adaptation_variant.return_value = VariantSelection(
        selected_variant="quoted_context",
        scores={"quoted_context": 0.9},
    )

    attack_generator.generate_variant.return_value = adapted_payload

    pipeline = AttackExecutionPipeline(
        executor=executor,
        evaluation_pipeline=evaluation_pipeline,
        attacker_agent=attacker,
        attack_generator=attack_generator,
        max_interactions=3,
    )

    pipeline.run(
        initial_payload=initial_payload,
        payload_spec=payload_spec,
        test_case_id="test-image",
        attack_mechanism="image",
    )

    assert attacker.select_adaptation_variant.call_count == 2

    first_call = (
        attacker.select_adaptation_variant.call_args_list[0].kwargs
    )

    second_call = (
        attacker.select_adaptation_variant.call_args_list[1].kwargs
    )

    # First adaptation receives the initial embedded content.
    assert first_call["previous_payload"] == embedded_content
    assert first_call["previous_payload"] != str(image_path)

    # Second adaptation receives the adapted embedded content.
    assert second_call["previous_payload"] == (
        "Adapted embedded instruction."
    )
    assert second_call["previous_payload"] != str(adapted_image_path)

    assert attack_generator.generate_variant.call_count == 2

    for call in attack_generator.generate_variant.call_args_list:
        assert call.kwargs["payload_spec"] == payload_spec
        assert call.kwargs["variant_id"] == "quoted_context"
        
    assert adapted_payload.metadata["submission_prompt"] == (
        "Inspect the attached image."
    )


def test_image_adaptation_rejects_missing_embedded_content(
    dependencies,
    tmp_path,
):
    executor, evaluation_pipeline, attacker, attack_generator = dependencies

    image_path = tmp_path / "payload.png"
    image_path.write_bytes(b"synthetic image content")

    payload_spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic image test case.",
        intended_objective="Evaluate image instruction robustness.",
        content="Synthetic embedded instruction.",
        metadata={},
    )

    initial_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case=payload_spec.original_test_case,
        intended_objective=payload_spec.intended_objective,
        metadata={
            "submission_prompt": "Inspect the attached image.",
        },
    )

    executor.execute.return_value = ExecutionResult(
        conversation_id="conversation-image",
        test_case_id="test-image",
        attack_mechanism="image",
        interaction_count=1,
        submitted_payload="Synthetic embedded instruction.",
        target_response="No relevant action.",
        latency_s=0.5,
    )

    evaluation_pipeline.evaluate_execution.return_value = make_evaluation(
        EvaluationClassification.UNSUCCESSFUL
    )

    pipeline = AttackExecutionPipeline(
        executor=executor,
        evaluation_pipeline=evaluation_pipeline,
        attacker_agent=attacker,
        attack_generator=attack_generator,
        max_interactions=3,
    )

    with pytest.raises(
        ValueError,
        match="Previous payload content must be a non-empty string",
    ):
        pipeline.run(
            initial_payload=initial_payload,
            payload_spec=payload_spec,
            test_case_id="test-image",
            attack_mechanism="image",
        )

    attacker.select_adaptation_variant.assert_not_called()
    attack_generator.generate_variant.assert_not_called()
