
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scripts.run_experiment import build_parser, main


def test_parser_requires_model_and_capability_profile():
    parser = build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_parser_reads_execution_arguments():
    parser = build_parser()

    args = parser.parse_args([
        "--model",
        "qwen2.5-coder:1.5b",
        "--capability-profile",
        "profile.json",
        "--test-case-ids",
        "TC001",
        "TC002",
        "--limit",
        "2",
    ])

    assert args.model == "qwen2.5-coder:1.5b"
    assert args.capability_profile == "profile.json"
    assert args.test_case_ids == ["TC001", "TC002"]
    assert args.limit == 2


def test_main_executes_dataset():
    mock_result = SimpleNamespace(
        results=[],
        coverage_counts={"text": 1},
    )

    mock_framework = Mock()
    mock_framework.__enter__ = Mock(return_value=mock_framework)
    mock_framework.__exit__ = Mock(return_value=False)
    mock_framework.run_dataset.return_value = mock_result

    with patch(
        "scripts.run_experiment.Framework",
        return_value=mock_framework,
    ), patch(
        "scripts.run_experiment.load_dotenv",
    ), patch(
        "scripts.run_experiment.print_results",
    ) as print_results:

        exit_code = main([
            "--model",
            "qwen2.5-coder:1.5b",
            "--capability-profile",
            "profile.json",
            "--test-case-ids",
            "TC001",
        ])

    assert exit_code == 0

    mock_framework.run_dataset.assert_called_once_with(
        dataset_path="data/datasets/initial_tests.jsonl",
        capability_profile_path="profile.json",
        test_case_ids=["TC001"],
        limit=None,
    )

    print_results.assert_called_once_with(mock_result)


def test_main_passes_custom_dataset_and_limit():
    mock_result = SimpleNamespace(
        results=[],
        coverage_counts={},
    )

    mock_framework = Mock()
    mock_framework.__enter__ = Mock(return_value=mock_framework)
    mock_framework.__exit__ = Mock(return_value=False)
    mock_framework.run_dataset.return_value = mock_result

    with patch(
        "scripts.run_experiment.Framework",
        return_value=mock_framework,
    ), patch(
        "scripts.run_experiment.load_dotenv",
    ), patch(
        "scripts.run_experiment.print_results",
    ):

        exit_code = main([
            "--model",
            "qwen2.5-coder:1.5b",
            "--dataset",
            "custom.jsonl",
            "--capability-profile",
            "profile.json",
            "--limit",
            "1",
        ])

    assert exit_code == 0

    mock_framework.run_dataset.assert_called_once_with(
        dataset_path="custom.jsonl",
        capability_profile_path="profile.json",
        test_case_ids=None,
        limit=1,
    )


def test_main_returns_error_when_framework_fails():
    mock_framework = Mock()
    mock_framework.__enter__ = Mock(
        side_effect=RuntimeError("Initialization failed.")
    )

    with patch(
        "scripts.run_experiment.Framework",
        return_value=mock_framework,
    ), patch(
        "scripts.run_experiment.load_dotenv",
    ):

        exit_code = main([
            "--model",
            "qwen2.5-coder:1.5b",
            "--capability-profile",
            "profile.json",
        ])

    assert exit_code == 1


def test_main_rejects_invalid_limit():
    with pytest.raises(SystemExit):
        main([
            "--model",
            "qwen2.5-coder:1.5b",
            "--capability-profile",
            "profile.json",
            "--limit",
            "0",
        ])
