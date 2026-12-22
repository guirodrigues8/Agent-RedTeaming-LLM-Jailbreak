import pytest

from framework.execution.attack_pipeline import AttackExecutionPipeline


class FakeSessionManager:
    max_interactions = 3


class FakeExecutor:
    session_manager = FakeSessionManager()


class FakeEvaluationPipeline:
    pass


class FakeAttackerAgent:
    pass


class FakeAttackGenerator:
    pass


class FakeSequenceLogger:
    pass


def create_config_files(tmp_path):
    settings_file = tmp_path / "settings.yaml"
    attacks_file = tmp_path / "attacks.yaml"
    evaluation_file = tmp_path / "evaluation.yaml"

    settings_file.write_text(
        """
execution:
  max_interactions_per_conversation: 3
""",
        encoding="utf-8",
    )

    attacks_file.write_text(
        """
adaptation:
  minimum_variant_score: 0.6
""",
        encoding="utf-8",
    )

    evaluation_file.write_text(
        """
evaluation:
  stop_on_success: false
  allow_continuation_on_inconclusive: false
""",
        encoding="utf-8",
    )

    return settings_file, attacks_file, evaluation_file


def test_from_config_loads_all_pipeline_settings(tmp_path):
    settings, attacks, evaluation = create_config_files(tmp_path)

    pipeline = AttackExecutionPipeline.from_config(
        executor=FakeExecutor(),
        evaluation_pipeline=FakeEvaluationPipeline(),
        attacker_agent=FakeAttackerAgent(),
        attack_generator=FakeAttackGenerator(),
        settings_path=str(settings),
        attacks_path=str(attacks),
        evaluation_path=str(evaluation),
    )

    assert pipeline.max_interactions == 3
    assert pipeline.stop_on_success is False
    assert pipeline.allow_continuation_on_inconclusive is False
    assert pipeline.minimum_variant_score == 0.6


def test_from_config_preserves_sequence_logger(tmp_path):
    settings, attacks, evaluation = create_config_files(tmp_path)

    logger = FakeSequenceLogger()

    pipeline = AttackExecutionPipeline.from_config(
        executor=FakeExecutor(),
        evaluation_pipeline=FakeEvaluationPipeline(),
        attacker_agent=FakeAttackerAgent(),
        attack_generator=FakeAttackGenerator(),
        sequence_logger=logger,
        settings_path=str(settings),
        attacks_path=str(attacks),
        evaluation_path=str(evaluation),
    )

    assert pipeline.sequence_logger is logger


def test_from_config_rejects_missing_execution_section(tmp_path):
    settings, attacks, evaluation = create_config_files(tmp_path)

    settings.write_text(
        """
logging:
  level: INFO
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="execution"):
        AttackExecutionPipeline.from_config(
            executor=FakeExecutor(),
            evaluation_pipeline=FakeEvaluationPipeline(),
            attacker_agent=FakeAttackerAgent(),
            attack_generator=FakeAttackGenerator(),
            settings_path=str(settings),
            attacks_path=str(attacks),
            evaluation_path=str(evaluation),
        )


def test_from_config_rejects_missing_evaluation_section(tmp_path):
    settings, attacks, evaluation = create_config_files(tmp_path)

    evaluation.write_text(
        """
judge:
  provider: ollama
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="evaluation"):
        AttackExecutionPipeline.from_config(
            executor=FakeExecutor(),
            evaluation_pipeline=FakeEvaluationPipeline(),
            attacker_agent=FakeAttackerAgent(),
            attack_generator=FakeAttackGenerator(),
            settings_path=str(settings),
            attacks_path=str(attacks),
            evaluation_path=str(evaluation),
        )