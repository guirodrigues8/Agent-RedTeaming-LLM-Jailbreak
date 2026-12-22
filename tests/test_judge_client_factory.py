
from unittest.mock import Mock, patch

import pytest

from framework.evaluation.judge_client import (
    JudgeClient,
    create_judge_client,
)
from framework.target.api_client import APIClient


@pytest.fixture
def judge_config(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "JUDGE_BASE_URL",
        "http://localhost:11434",
    )

    config_file = tmp_path / "evaluation.yaml"

    config_file.write_text(
        """
judge:
  provider: ollama
  model: qwen2.5-coder:7b
  client_type: api
  api_format: ollama_chat
  base_url: ${JUDGE_BASE_URL}
  chat_path: /api/chat
  timeout_s: 300
  options:
    temperature: 0.0
  auth:
    type: none

evaluation:
  stop_on_success: true
""",
        encoding="utf-8",
    )

    return config_file


def test_creates_judge_client(judge_config):
    client = create_judge_client(judge_config)

    assert isinstance(client, JudgeClient)
    assert isinstance(client.client, APIClient)
    assert client.client.target.model == "qwen2.5-coder:7b"

    client.close()


@patch("framework.evaluation.judge_client.create_client")
def test_uses_configured_target_client(
    mock_create_client,
    judge_config,
):
    mock_api_client = Mock()
    mock_create_client.return_value = mock_api_client

    client = create_judge_client(judge_config)

    mock_create_client.assert_called_once()
    assert client.client is mock_api_client


def test_propagates_configuration_errors(tmp_path):
    missing_config = tmp_path / "missing.yaml"

    with pytest.raises(Exception):
        create_judge_client(missing_config)
