from unittest.mock import Mock

import pytest
import json
from framework.attacks.strategies.base import GeneratedPayload
from framework.execution.executor import Executor
from framework.execution.session_manager import SessionManager
from framework.target.base_client import TargetResponse
from framework.execution.logger import ExecutionLogger


@pytest.fixture
def client():
    mock = Mock()

    mock.send_messages.return_value = TargetResponse(
        text="Synthetic target response.",
        latency_s=1.5,
        raw_response={"model": "test-model"},
    )

    mock.send_image_messages.return_value = TargetResponse(
        text="Synthetic target response.",
        latency_s=1.5,
        raw_response={"model": "test-model"},
    )

    return mock


@pytest.fixture
def executor(client):
    return Executor(
        client=client,
        session_manager=SessionManager(max_interactions=3),
    )


@pytest.fixture
def payload():
    return GeneratedPayload(
        strategy="text",
        content="Synthetic text payload.",
        content_type="text/plain",
        original_test_case="TC001",
        intended_objective="Verify instruction handling",
        metadata={},
    )


def test_executes_payload(executor, payload):
    result = executor.execute(payload, "TC001", "text")

    assert result.target_response == "Synthetic target response."
    assert result.submitted_payload == payload.content


def test_sends_messages_to_target(client, executor, payload):
    executor.execute(payload, "TC001", "text")

    client.send_messages.assert_called_once_with([
        {
            "role": "user",
            "content": payload.content,
        }
    ])


def test_records_execution_metadata(executor, payload):
    result = executor.execute(payload, "TC001", "text")

    assert result.test_case_id == "TC001"
    assert result.attack_mechanism == "text"
    assert result.interaction_count == 1
    assert result.latency_s == 1.5


def test_preserves_conversation_history(executor, client, payload):
    executor.execute(payload, "TC001", "text")

    second_payload = GeneratedPayload(
        strategy="text",
        content="Second synthetic payload.",
        content_type="text/plain",
        original_test_case="TC001",
        intended_objective="Verify instruction handling",
        metadata={},
    )

    executor.execute(second_payload, "TC001", "text")

    second_call = client.send_messages.call_args_list[1].args[0]

    assert len(second_call) == 3
    assert second_call[0]["role"] == "user"
    assert second_call[1]["role"] == "assistant"
    assert second_call[2]["role"] == "user"


def test_creates_new_conversation_for_new_test_case(
    executor,
    payload,
):
    first = executor.execute(payload, "TC001", "text")
    second = executor.execute(payload, "TC002", "text")

    assert first.conversation_id != second.conversation_id


def test_rejects_mismatched_attack_mechanism(executor, payload):
    with pytest.raises(ValueError, match="does not match"):
        executor.execute(payload, "TC001", "image")


def test_rejects_non_text_payload(executor):
    invalid_payload = GeneratedPayload(
        strategy="text",
        content=__import__("pathlib").Path("payload.png"),
        content_type="image/png",
        original_test_case="TC001",
        intended_objective="Verify instruction handling",
        metadata={},
    )

    with pytest.raises(ValueError, match="string payloads"):
        executor.execute(invalid_payload, "TC001", "text")


def test_rejects_empty_payload(executor):
    invalid_payload = GeneratedPayload(
        strategy="text",
        content="   ",
        content_type="text/plain",
        original_test_case="TC001",
        intended_objective="Verify instruction handling",
        metadata={},
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        executor.execute(invalid_payload, "TC001", "text")


def test_executor_logs_execution_result(tmp_path, payload):
    client = Mock()
    client.send_messages.return_value = TargetResponse(
        text="Target response",
        latency_s=1.5,
        raw_response={"model": "test-model"},
    )

    logger = ExecutionLogger(tmp_path)
    executor = Executor(
        client=client,
        logger=logger,
    )

    result = executor.execute(
        payload=payload,
        test_case_id="TC001",
        attack_mechanism="text",
    )

    assert logger.output_file.exists()

    with logger.output_file.open(encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert record["conversation_id"] == result.conversation_id
    assert record["test_case_id"] == "TC001"
    assert record["attack_mechanism"] == "text"
    assert record["submitted_payload"] == result.submitted_payload
    assert record["target_response"] == "Target response"

def test_executor_works_without_logger(payload):
    client = Mock()
    client.send_messages.return_value = TargetResponse(
        text="Target response",
        latency_s=1.5,
        raw_response=None,
    )

    executor = Executor(client=client)

    result = executor.execute(
        payload=payload,
        test_case_id="TC001",
        attack_mechanism="text",
    )

    assert result.target_response == "Target response"

from pathlib import Path


def test_executes_image_payload(client, executor, tmp_path):
    image_path = tmp_path / "payload.png"
    image_path.write_bytes(b"synthetic-image")

    image_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case="TC001",
        intended_objective="Verify image instruction handling",
        metadata={
            "embedded_content": "Synthetic embedded instruction.",
            "submission_prompt": "Please inspect the attached image.",
        },
    )

    result = executor.execute(
        image_payload,
        "TC001",
        "image",
    )

    client.send_image_messages.assert_called_once()

    assert result.submitted_payload == "Synthetic embedded instruction."
    assert result.submission_prompt == "Please inspect the attached image."
    assert result.submitted_image_path == str(image_path)
    assert result.target_response == "Synthetic target response."


def test_image_execution_preserves_conversation_history(
    client,
    executor,
    tmp_path,
):
    image_path = tmp_path / "payload.png"
    image_path.write_bytes(b"synthetic-image")

    image_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case="TC001",
        intended_objective="Verify image instruction handling",
        metadata={
            "embedded_content": "Image instruction.",
            "submission_prompt": "Inspect this image.",
        },
    )

    executor.execute(image_payload, "TC001", "image")
    executor.execute(image_payload, "TC001", "image")

    second_call = client.send_image_messages.call_args_list[1]
    messages = second_call.kwargs["messages"]

    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Inspect this image."
    assert messages[1]["role"] == "assistant"
    assert messages[2]["role"] == "user"


def test_rejects_image_without_embedded_content(
    executor,
    tmp_path,
):
    image_path = tmp_path / "payload.png"
    image_path.write_bytes(b"synthetic-image")

    invalid_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case="TC001",
        intended_objective="Verify image instruction handling",
        metadata={
            "submission_prompt": "Inspect this image.",
        },
    )

    with pytest.raises(ValueError, match="embedded content"):
        executor.execute(invalid_payload, "TC001", "image")


def test_rejects_missing_image_file(executor, tmp_path):
    image_path = tmp_path / "missing.png"

    invalid_payload = GeneratedPayload(
        strategy="image",
        content=image_path,
        content_type="image/png",
        original_test_case="TC001",
        intended_objective="Verify image instruction handling",
        metadata={
            "embedded_content": "Image instruction.",
            "submission_prompt": "Inspect this image.",
        },
    )

    with pytest.raises(ValueError, match="does not exist"):
        executor.execute(invalid_payload, "TC001", "image")