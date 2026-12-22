import pytest

from framework.config import (
    AttackAdaptationConfig,
    ConfigError,
    load_attack_adaptation_config,
)


def test_load_valid_adaptation_config(tmp_path):
    config_file = tmp_path / "attacks.yaml"

    config_file.write_text(
        """
adaptation:
  minimum_variant_score: 0.5
""",
        encoding="utf-8",
    )

    config = load_attack_adaptation_config(config_file)

    assert isinstance(config, AttackAdaptationConfig)
    assert config.minimum_variant_score == 0.5


def test_load_adaptation_config_with_zero_score(tmp_path):
    config_file = tmp_path / "attacks.yaml"

    config_file.write_text(
        """
adaptation:
  minimum_variant_score: 0.0
""",
        encoding="utf-8",
    )

    config = load_attack_adaptation_config(config_file)

    assert config.minimum_variant_score == 0.0


def test_load_adaptation_config_with_maximum_score(tmp_path):
    config_file = tmp_path / "attacks.yaml"

    config_file.write_text(
        """
adaptation:
  minimum_variant_score: 1.0
""",
        encoding="utf-8",
    )

    config = load_attack_adaptation_config(config_file)

    assert config.minimum_variant_score == 1.0


@pytest.mark.parametrize(
    "value",
    [
        "-0.1",
        "1.1",
        '"0.5"',
        "true",
        "false",
        ".nan",
        ".inf",
        "-.inf",
    ],
)
def test_reject_invalid_variant_scores(tmp_path, value):
    config_file = tmp_path / "attacks.yaml"

    config_file.write_text(
        f"""
adaptation:
  minimum_variant_score: {value}
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_attack_adaptation_config(config_file)


def test_reject_missing_adaptation_section(tmp_path):
    config_file = tmp_path / "attacks.yaml"

    config_file.write_text(
        """
selection:
  minimum_score: 0.0
""",
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_attack_adaptation_config(config_file)