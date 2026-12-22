
from unittest.mock import Mock, patch

import pytest

from framework.config import ConfigError, TargetConfig
from framework.evaluation.factory import create_judge_client
from framework.evaluation.judge_client import JudgeClient
from framework.target.api_client import APIClient


@pytest.fixture
def judge_config():
    return TargetConfig(
        provider="ollama",
        model="qwen2.5-coder:7b",
        client_type="api",
        api_format="ollama_chat",
        base_url="http://localhost:11434",
        chat_path="/api/chat",
        timeout_s=300,
        options={"temperature": 0.0},
    )


@patch("framework.evaluation.factory.create_client")
@patch("framework.evaluation.factory.load_judge_config")
def test_creates_judge_client(
    mock_load_config,
    mock_create_client,
    judge_config,
):
    mock_load_config.return_value = judge_config

    underlying_client = Mock(spec=APIClient)
    mock_create_client.return_value = underlying_client

    judge_client = create_judge_client()

    assert isinstance(judge_client, JudgeClient)
    assert judge_client.client is underlying_client

    mock_load_config.assert_called_once_with(
        "config/evaluation.yaml"
    )
    mock_create_client.assert_called_once_with(judge_config)


@patch("framework.evaluation.factory.create_client")
@patch("framework.evaluation.factory.load_judge_config")
def test_uses_custom_config_path(
    mock_load_config,
    mock_create_client,
    judge_config,
):
    mock_load_config.return_value = judge_config

    create_judge_client("custom/evaluation.yaml")

    mock_load_config.assert_called_once_with(
        "custom/evaluation.yaml"
    )


@patch("framework.evaluation.factory.create_client")
@patch("framework.evaluation.factory.load_judge_config")
def test_propagates_configuration_errors(
    mock_load_config,
    mock_create_client,
):
    mock_load_config.side_effect = ConfigError(
        "Invalid Judge configuration."
    )

    with pytest.raises(ConfigError, match="Invalid Judge configuration"):
        create_judge_client()

    mock_create_client.assert_not_called()


@patch("framework.evaluation.factory.create_client")
@patch("framework.evaluation.factory.load_judge_config")
def test_propagates_client_creation_errors(
    mock_load_config,
    mock_create_client,
    judge_config,
):
    mock_load_config.return_value = judge_config
    mock_create_client.side_effect = RuntimeError(
        "Could not create API client."
    )

    with pytest.raises(RuntimeError, match="Could not create API client"):
        create_judge_client()
