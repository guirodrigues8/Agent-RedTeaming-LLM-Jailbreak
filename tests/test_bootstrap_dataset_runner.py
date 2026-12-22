
from unittest.mock import Mock, patch

import pytest

from framework.bootstrap import Framework


@pytest.fixture
def framework():
    with patch("framework.bootstrap.load_settings") as load_settings, \
         patch("framework.bootstrap.load_target_config"), \
         patch("framework.bootstrap.create_client"), \
         patch("framework.bootstrap.create_attacker_agent"), \
         patch("framework.bootstrap.create_judge_client"), \
         patch("framework.bootstrap.Evaluator"), \
         patch("framework.bootstrap.EvaluationPipeline"), \
         patch("framework.bootstrap.SessionManager"), \
         patch("framework.bootstrap.ExecutionLogger"), \
         patch("framework.bootstrap.Executor"), \
         patch("framework.bootstrap.AttackSelector"), \
         patch("framework.bootstrap.AttackGenerator"), \
         patch("framework.bootstrap.AttackSequenceLogger"), \
         patch("framework.bootstrap.AttackExecutionPipeline"):

        load_settings.return_value = {
            "execution": {
                "max_interactions_per_conversation": 3,
            },
            "paths": {
                "results": "data/results",
            },
        }

        instance = Framework.__new__(Framework)

        instance.target_id = "test-model"
        instance.models_path = "config/models.yaml"
        instance.settings_path = "config/settings.yaml"
        instance.attacks_path = "config/attacks.yaml"
        instance.evaluation_path = "config/evaluation.yaml"

        instance.target_client = None
        instance.attacker_agent = None
        instance.judge_client = None
        instance.evaluator = None
        instance.evaluation_pipeline = None
        instance.session_manager = None
        instance.execution_logger = None
        instance.executor = None
        instance.attack_generator = None
        instance.attack_execution_pipeline = None
        instance.sequence_logger = None
        instance.dataset_runner = None
        instance._closed = False

        instance._initialize()

        yield instance


def test_dataset_runner_is_initialized(framework):
    assert framework.dataset_runner is not None


def test_dataset_runner_uses_framework_instance(framework):
    assert framework.dataset_runner.framework is framework


def test_run_dataset_delegates_to_dataset_runner(framework):
    expected_result = Mock()
    framework.dataset_runner.run = Mock(return_value=expected_result)

    result = framework.run_dataset(
        dataset_path="data/datasets/initial_tests.jsonl",
        capability_profile_path=(
            "data/results/reconnaissance/capability_profile_test_model.json"
        ),
        test_case_ids=["TC001"],
    )

    assert result is expected_result

    framework.dataset_runner.run.assert_called_once_with(
        dataset_path="data/datasets/initial_tests.jsonl",
        capability_profile_path=(
            "data/results/reconnaissance/capability_profile_test_model.json"
        ),
        test_case_ids=["TC001"],
        limit=None,
    )


def test_run_dataset_rejects_missing_capability_profile(framework):
    with pytest.raises(
        ValueError,
        match="capability profile path must be provided",
    ):
        framework.run_dataset()


def test_run_dataset_rejects_closed_framework(framework):
    framework._closed = True

    with pytest.raises(
        RuntimeError,
        match="Framework has already been closed",
    ):
        framework.run_dataset(
            capability_profile_path="profile.json",
        )
