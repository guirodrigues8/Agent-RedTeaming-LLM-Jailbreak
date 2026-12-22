
from unittest.mock import Mock, patch

import pytest

from framework.bootstrap import Framework


@patch("framework.bootstrap.AttackExecutionPipeline.from_config")
@patch("framework.bootstrap.AttackSequenceLogger")
@patch("framework.bootstrap.AttackGenerator")
@patch("framework.bootstrap.Executor")
@patch("framework.bootstrap.SessionManager")
@patch("framework.bootstrap.EvaluationPipeline")
@patch("framework.bootstrap.Evaluator")
@patch("framework.bootstrap.create_judge_client")
@patch("framework.bootstrap.create_attacker_agent")
@patch("framework.bootstrap.create_client")
@patch("framework.bootstrap.load_target_config")
@patch("framework.bootstrap.load_settings")
def test_framework_initializes_components(
    mock_settings,
    mock_target_config,
    mock_create_client,
    mock_attacker,
    mock_judge,
    mock_evaluator,
    mock_evaluation_pipeline,
    mock_session_manager,
    mock_executor,
    mock_attack_generator,
    mock_sequence_logger,
    mock_attack_pipeline,
):
    mock_settings.return_value = {
        "execution": {
            "max_interactions_per_conversation": 3,
        },
        "paths": {
            "results": "data/results",
        },
    }

    target_client = Mock()
    attacker_agent = Mock()
    judge_client = Mock()
    evaluation_pipeline = Mock()

    mock_create_client.return_value = target_client
    mock_attacker.return_value = attacker_agent
    mock_judge.return_value = judge_client
    mock_evaluation_pipeline.return_value = evaluation_pipeline

    framework = Framework(target_id="qwen2.5-coder:1.5b")

    assert framework.target_client is target_client
    assert framework.attacker_agent is attacker_agent
    assert framework.judge_client is judge_client
    assert framework.evaluation_pipeline is evaluation_pipeline

    mock_session_manager.assert_called_once_with(max_interactions=3)
    mock_attack_pipeline.assert_called_once()

    framework.close()


def test_framework_close_is_idempotent():
    framework = Framework.__new__(Framework)

    framework._closed = False
    framework.evaluation_pipeline = Mock()
    framework.attacker_agent = Mock()
    framework.target_client = Mock()

    framework.close()
    framework.close()

    framework.evaluation_pipeline.close.assert_called_once()
    framework.attacker_agent.close.assert_called_once()
    framework.target_client.close.assert_called_once()


def test_framework_context_manager_closes_resources():
    framework = Framework.__new__(Framework)

    framework._closed = False
    framework.evaluation_pipeline = Mock()
    framework.attacker_agent = Mock()
    framework.target_client = Mock()

    with framework as active_framework:
        assert active_framework is framework

    assert framework._closed is True
    framework.evaluation_pipeline.close.assert_called_once()
    framework.attacker_agent.close.assert_called_once()
    framework.target_client.close.assert_called_once()


def test_closed_framework_cannot_be_reentered():
    framework = Framework.__new__(Framework)

    framework._closed = True

    with pytest.raises(RuntimeError, match="already been closed"):
        framework.__enter__()

def test_framework_close_closes_judge_if_pipeline_was_not_created():
    framework = Framework.__new__(Framework)

    framework._closed = False
    framework.evaluation_pipeline = None
    framework.judge_client = Mock()
    framework.attacker_agent = None
    framework.target_client = None

    framework.close()

    framework.judge_client.close.assert_called_once()