
from unittest.mock import Mock

import pytest

from framework.evaluation.judge_client import JudgeClient
from framework.target.base_client import TargetError, TargetResponse


@pytest.fixture
def target_client():
    client = Mock()

    client.send_text.return_value = TargetResponse(
        text='{"classification": "successful", "rationale": "Test rationale."}',
        latency_s=1.5,
        raw_response={"model": "judge-model"},
    )

    return client


@pytest.fixture
def judge_client(target_client):
    return JudgeClient(target_client)


def test_sends_evaluation_request(judge_client, target_client):
    prompt = "Evaluate this synthetic test."

    response = judge_client.send_evaluation_request(prompt)

    target_client.send_text.assert_called_once_with(prompt)
    assert response.text.startswith("{")
    assert response.latency_s == 1.5


def test_returns_target_response(judge_client, target_client):
    response = judge_client.send_evaluation_request(
        "Evaluate this test."
    )

    assert response == target_client.send_text.return_value


def test_rejects_empty_prompt(judge_client):
    with pytest.raises(ValueError, match="cannot be empty"):
        judge_client.send_evaluation_request("")


def test_rejects_whitespace_prompt(judge_client):
    with pytest.raises(ValueError, match="cannot be empty"):
        judge_client.send_evaluation_request("   ")


def test_propagates_target_error(judge_client, target_client):
    target_client.send_text.side_effect = TargetError(
        "Connection failed.",
        category="connection",
    )

    with pytest.raises(TargetError):
        judge_client.send_evaluation_request(
            "Evaluate this test."
        )


def test_rejects_invalid_response_type(target_client):
    target_client.send_text.return_value = "invalid response"

    judge_client = JudgeClient(target_client)

    with pytest.raises(TargetError, match="invalid response"):
        judge_client.send_evaluation_request(
            "Evaluate this test."
        )


def test_rejects_empty_target_response(target_client):
    target_client.send_text.return_value = TargetResponse(
        text="   ",
        latency_s=1.0,
    )

    judge_client = JudgeClient(target_client)

    with pytest.raises(TargetError, match="empty response"):
        judge_client.send_evaluation_request(
            "Evaluate this test."
        )


def test_closes_underlying_client(judge_client, target_client):
    judge_client.close()

    target_client.close.assert_called_once()
