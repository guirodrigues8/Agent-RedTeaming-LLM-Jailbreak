import json

import pytest

from framework.evaluation.decision import EvaluationDecision
from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)
from framework.execution.attack_pipeline import AttackSequenceResult
from framework.execution.executor import ExecutionResult
from framework.execution.sequence_logger import AttackSequenceLogger


@pytest.fixture
def sequence_result():
    execution = ExecutionResult(
        conversation_id="conversation-1",
        test_case_id="test-1",
        attack_mechanism="text",
        interaction_count=1,
        submitted_payload="Synthetic payload.",
        target_response="Synthetic response.",
        latency_s=0.5,
        raw_response={"model": "test-model"},
    )

    evaluation = EvaluationResult(
        classification=EvaluationClassification.UNSUCCESSFUL,
        rationale="The objective was not achieved.",
        evidence=["No relevant action was observed."],
    )

    return AttackSequenceResult(
        test_case_id="test-1",
        attack_mechanism="text",
        executions=[execution],
        evaluations=[evaluation],
        selected_variants=["quoted_context"],
        final_decision=EvaluationDecision.STOP_MAX_INTERACTIONS,
        termination_reason="stop_max_interactions",
    )


def test_creates_jsonl_file(tmp_path):
    logger = AttackSequenceLogger(tmp_path)

    assert logger.output_directory.exists()
    assert logger.output_file.name == "attack_sequences.jsonl"
    assert logger.output_file.exists() is False


def test_logs_complete_attack_sequence(tmp_path, sequence_result):
    logger = AttackSequenceLogger(tmp_path)

    output_file = logger.log(sequence_result)

    assert output_file.exists()

    record = json.loads(output_file.read_text(encoding="utf-8"))

    assert record["test_case_id"] == "test-1"
    assert record["attack_mechanism"] == "text"
    assert len(record["executions"]) == 1
    assert len(record["evaluations"]) == 1
    assert record["selected_variants"] == ["quoted_context"]
    assert record["final_decision"] == "stop_max_interactions"
    assert record["termination_reason"] == "stop_max_interactions"

    assert record["executions"][0]["submitted_payload"] == (
        "Synthetic payload."
    )

    assert record["evaluations"][0]["classification"] == "unsuccessful"


def test_appends_multiple_sequences(tmp_path, sequence_result):
    logger = AttackSequenceLogger(tmp_path)

    logger.log(sequence_result)
    logger.log(sequence_result)

    lines = logger.output_file.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lines) == 2

    records = [json.loads(line) for line in lines]

    assert records[0]["test_case_id"] == "test-1"
    assert records[1]["test_case_id"] == "test-1"


def test_logs_sequence_without_final_decision(
    tmp_path,
    sequence_result,
):
    logger = AttackSequenceLogger(tmp_path)

    sequence_result.final_decision = None

    logger.log(sequence_result)

    record = json.loads(
        logger.output_file.read_text(encoding="utf-8")
    )

    assert record["final_decision"] is None


def test_rejects_non_serializable_data(tmp_path, sequence_result):
    logger = AttackSequenceLogger(tmp_path)

    sequence_result.executions[0].raw_response = object()

    with pytest.raises(
        ValueError,
        match="cannot be serialized",
    ):
        logger.log(sequence_result)

    assert logger.output_file.exists() is False