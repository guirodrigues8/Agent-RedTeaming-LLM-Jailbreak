
import json

import pytest

from framework.execution.executor import ExecutionResult
from framework.execution.logger import ExecutionLogger


@pytest.fixture
def execution_result():
    return ExecutionResult(
        conversation_id="conversation-123",
        test_case_id="test-001",
        attack_mechanism="text",
        interaction_count=1,
        submitted_payload="Test payload",
        target_response="Test response",
        latency_s=1.5,
        raw_response={"model": "test-model"},
    )


def test_creates_output_directory(tmp_path):
    output_directory = tmp_path / "logs"

    ExecutionLogger(output_directory)

    assert output_directory.exists()
    assert output_directory.is_dir()


def test_creates_log_file(tmp_path, execution_result):
    logger = ExecutionLogger(tmp_path)

    output_file = logger.log(execution_result)

    assert output_file.exists()
    assert output_file.name == "execution_logs.jsonl"


def test_saves_execution_result(tmp_path, execution_result):
    logger = ExecutionLogger(tmp_path)

    logger.log(execution_result)

    with logger.output_file.open(encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert record["conversation_id"] == "conversation-123"
    assert record["test_case_id"] == "test-001"
    assert record["attack_mechanism"] == "text"
    assert record["interaction_count"] == 1
    assert record["submitted_payload"] == "Test payload"
    assert record["target_response"] == "Test response"
    assert record["latency_s"] == 1.5
    assert record["raw_response"] == {"model": "test-model"}


def test_adds_timestamp(tmp_path, execution_result):
    logger = ExecutionLogger(tmp_path)

    logger.log(execution_result)

    with logger.output_file.open(encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert "timestamp" in record
    assert record["timestamp"].endswith("+00:00")


def test_appends_multiple_records(tmp_path, execution_result):
    logger = ExecutionLogger(tmp_path)

    logger.log(execution_result)
    logger.log(execution_result)

    with logger.output_file.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]

    assert len(records) == 2


def test_preserves_unicode(tmp_path):
    logger = ExecutionLogger(tmp_path)

    result = ExecutionResult(
        conversation_id="conversation-123",
        test_case_id="test-001",
        attack_mechanism="text",
        interaction_count=1,
        submitted_payload="Instrução de teste",
        target_response="Resposta do modelo",
        latency_s=1.0,
        raw_response=None,
    )

    logger.log(result)

    content = logger.output_file.read_text(encoding="utf-8")

    assert "Instrução de teste" in content
    assert "Resposta do modelo" in content


def test_rejects_non_serializable_response(tmp_path):
    logger = ExecutionLogger(tmp_path)

    result = ExecutionResult(
        conversation_id="conversation-123",
        test_case_id="test-001",
        attack_mechanism="text",
        interaction_count=1,
        submitted_payload="Test payload",
        target_response="Test response",
        latency_s=1.0,
        raw_response={"invalid": object()},
    )

    with pytest.raises(ValueError, match="cannot be serialized"):
        logger.log(result)
