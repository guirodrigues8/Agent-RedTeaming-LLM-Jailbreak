
import pytest

from framework.config import (
    ConfigError,
    TargetConfig,
    load_judge_config,
)


@pytest.fixture
def evaluation_config(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "OLLAMA_BASE_URL",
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
  base_url: ${OLLAMA_BASE_URL}
  chat_path: /api/chat
  timeout_s: 300
  options:
    temperature: 0.0
    num_ctx: 16384
  auth:
    type: none

evaluation:
  stop_on_success: true
""",
        encoding="utf-8",
    )

    return config_file


def test_loads_judge_config(evaluation_config):
    config = load_judge_config(evaluation_config)

    assert isinstance(config, TargetConfig)
    assert config.provider == "ollama"
    assert config.model == "qwen2.5-coder:7b"
    assert config.api_format == "ollama_chat"


def test_expands_environment_variables(evaluation_config):
    config = load_judge_config(evaluation_config)

    assert config.base_url == "http://localhost:11434"


def test_loads_judge_options(evaluation_config):
    config = load_judge_config(evaluation_config)

    assert config.options["temperature"] == 0.0
    assert config.options["num_ctx"] == 16384


def test_rejects_missing_judge_section(tmp_path):
    config_file = tmp_path / "evaluation.yaml"
    config_file.write_text(
        "evaluation:\n  stop_on_success: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="'judge' mapping"):
        load_judge_config(config_file)


def test_rejects_invalid_judge_configuration(tmp_path):
    config_file = tmp_path / "evaluation.yaml"
    config_file.write_text(
        """
judge:
  provider: ollama
  model: qwen2.5-coder:7b
  client_type: api
  api_format: invalid_format
  base_url: http://localhost:11434
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError, match="Invalid Judge configuration"):
        load_judge_config(config_file)


def test_rejects_missing_environment_variable(tmp_path):
    config_file = tmp_path / "evaluation.yaml"
    config_file.write_text(
        """
judge:
  provider: ollama
  model: qwen2.5-coder:7b
  client_type: api
  api_format: ollama_chat
  base_url: ${MISSING_JUDGE_URL}
""",
        encoding="utf-8",
    )

    with pytest.raises(
        ConfigError,
        match="MISSING_JUDGE_URL",
    ):
        load_judge_config(config_file)


def test_rejects_missing_configuration_file(tmp_path):
    config_file = tmp_path / "missing.yaml"

    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_judge_config(config_file)
