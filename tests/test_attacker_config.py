import pytest

from framework.config import (
    ConfigError,
    load_attacker_config,
)


def test_load_valid_attacker_config(tmp_path):
    config_file = tmp_path / "models.yaml"

    config_file.write_text(
        """
attackers:
  default:
    provider: ollama
    model: test-model
    client_type: api
    api_format: ollama_chat
    base_url: http://localhost:11434
    chat_path: /api/chat
""",
        encoding="utf-8",
    )

    config = load_attacker_config(config_path=config_file)

    assert config.provider == "ollama"
    assert config.model == "test-model"
    assert config.base_url == "http://localhost:11434"


def test_load_specific_attacker(tmp_path):
    config_file = tmp_path / "models.yaml"

    config_file.write_text(
        """
attackers:
  default:
    provider: ollama
    model: model-a
    api_format: ollama_chat
    base_url: http://localhost:11434

  secondary:
    provider: ollama
    model: model-b
    api_format: ollama_chat
    base_url: http://localhost:11434
""",
        encoding="utf-8",
    )

    config = load_attacker_config(
        attacker_id="secondary",
        config_path=config_file,
    )

    assert config.model == "model-b"


def test_reject_missing_attacker_section(tmp_path):
    config_file = tmp_path / "models.yaml"

    config_file.write_text(
        """
targets:
  test:
    model: test-model
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_attacker_config(config_path=config_file)


def test_reject_unknown_attacker(tmp_path):
    config_file = tmp_path / "models.yaml"

    config_file.write_text(
        """
attackers:
  default:
    provider: ollama
    model: test-model
    api_format: ollama_chat
    base_url: http://localhost:11434
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_attacker_config(
            attacker_id="unknown",
            config_path=config_file,
        )


def test_reject_invalid_attacker_configuration(tmp_path):
    config_file = tmp_path / "models.yaml"

    config_file.write_text(
        """
attackers:
  default:
    provider: ollama
    model: test-model
    api_format: invalid_format
    base_url: http://localhost:11434
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_attacker_config(config_path=config_file)