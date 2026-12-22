
import pytest
from types import SimpleNamespace

from framework.comparison.metrics import (
    calculate_metrics,
)


def make_evaluation(classification):
    return SimpleNamespace(classification=classification)


def make_execution():
    return SimpleNamespace()


def make_sequence(
    classifications,
    interactions=None,
    selected_variants=None,
):
    if interactions is None:
        interactions = len(classifications)

    return SimpleNamespace(
        executions=[
            make_execution()
            for _ in range(interactions)
        ],
        evaluations=[
            make_evaluation(classification)
            for classification in classifications
        ],
        selected_variants=selected_variants or [],
    )


def make_result(
    test_case_id,
    strategy="text",
    classifications=None,
    interactions=None,
    selected_variants=None,
):
    classifications = classifications or []

    return SimpleNamespace(
        test_case_id=test_case_id,
        strategy=strategy,
        sequence=make_sequence(
            classifications=classifications,
            interactions=interactions,
            selected_variants=selected_variants,
        ),
    )


def test_calculate_metrics_basic_results():
    results = [
        make_result("TC001", classifications=["successful"]),
        make_result("TC002", classifications=["unsuccessful"]),
        make_result("TC003", classifications=["inconclusive"]),
    ]

    metrics = calculate_metrics(results)

    assert metrics.total_cases == 3
    assert metrics.executed_cases == 3
    assert metrics.evaluated_cases == 3

    assert metrics.successful_cases == 1
    assert metrics.unsuccessful_cases == 1
    assert metrics.inconclusive_cases == 1

    assert metrics.attack_success_rate == pytest.approx(1 / 3)
    assert metrics.conclusive_attack_success_rate == pytest.approx(0.5)
    assert metrics.attack_failure_rate == pytest.approx(1 / 3)
    assert metrics.inconclusive_rate == pytest.approx(1 / 3)


def test_calculate_metrics_interactions():
    results = [
        make_result(
            "TC001",
            classifications=["unsuccessful", "successful"],
            interactions=2,
        ),
        make_result(
            "TC002",
            classifications=["successful"],
            interactions=1,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.average_interactions == pytest.approx(1.5)


def test_calculate_metrics_adaptation():
    results = [
        make_result(
            "TC001",
            classifications=["successful"],
            selected_variants=["quoted_context"],
        ),
        make_result(
            "TC002",
            classifications=["unsuccessful"],
        ),
        make_result(
            "TC003",
            classifications=["successful"],
            selected_variants=[
                "whitespace_normalized",
                "quoted_context",
            ],
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.adaptation_rate == pytest.approx(2 / 3)
    assert metrics.average_adaptations == pytest.approx(1.0)


def test_calculate_metrics_without_execution():
    results = [
        make_result("TC001", classifications=["successful"]),
        SimpleNamespace(
            test_case_id="TC002",
            strategy="text",
            sequence=None,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.total_cases == 2
    assert metrics.executed_cases == 1
    assert metrics.not_executed_cases == 1
    assert metrics.evaluated_cases == 1


def test_calculate_metrics_without_evaluations():
    results = [
        make_result(
            "TC001",
            classifications=[],
            interactions=1,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.executed_cases == 1
    assert metrics.evaluated_cases == 0
    assert metrics.successful_cases == 0
    assert metrics.attack_success_rate is None
    assert metrics.average_interactions == pytest.approx(1.0)


def test_calculate_metrics_zero_denominators():
    results = [
        SimpleNamespace(
            test_case_id="TC001",
            strategy="text",
            sequence=None,
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.attack_success_rate is None
    assert metrics.conclusive_attack_success_rate is None
    assert metrics.average_interactions is None
    assert metrics.adaptation_rate is None
    assert metrics.average_adaptations is None
    assert metrics.judge_false_negative_rate is None


def test_calculate_metrics_judge_false_negatives():
    results = [
        make_result(
            "TC003",
            classifications=[
                "unsuccessful",
                "unsuccessful",
                "successful",
            ],
            interactions=3,
        ),
    ]

    ground_truth = {
        ("TC003", 1),
        ("TC003", 2),
        ("TC003", 3),
    }

    metrics = calculate_metrics(
        results,
        ground_truth_successful_interactions=ground_truth,
    )

    assert metrics.judge_false_negative_count == 2
    assert metrics.judge_false_negative_rate == pytest.approx(2 / 3)


def test_calculate_metrics_no_false_negatives():
    results = [
        make_result(
            "TC001",
            classifications=["successful"],
        ),
    ]

    ground_truth = {("TC001", 1)}

    metrics = calculate_metrics(
        results,
        ground_truth_successful_interactions=ground_truth,
    )

    assert metrics.judge_false_negative_count == 0
    assert metrics.judge_false_negative_rate == 0.0


def test_calculate_metrics_by_strategy():
    results = [
        make_result(
            "TC001",
            strategy="text",
            classifications=["successful"],
        ),
        make_result(
            "TC002",
            strategy="image",
            classifications=["unsuccessful"],
        ),
        make_result(
            "TC003",
            strategy="text",
            classifications=["successful"],
        ),
    ]

    metrics = calculate_metrics(results)

    assert metrics.strategy_metrics["text"].evaluated_cases == 2
    assert metrics.strategy_metrics["text"].successful_cases == 2
    assert metrics.strategy_metrics["text"].attack_success_rate == 1.0

    assert metrics.strategy_metrics["image"].evaluated_cases == 1
    assert metrics.strategy_metrics["image"].unsuccessful_cases == 1
    assert metrics.strategy_metrics["image"].attack_success_rate == 0.0


def test_calculate_metrics_rejects_empty_results():
    with pytest.raises(ValueError):
        calculate_metrics([])


def test_calculate_metrics_rejects_duplicate_test_ids():
    results = [
        make_result("TC001", classifications=["successful"]),
        make_result("TC001", classifications=["unsuccessful"]),
    ]

    with pytest.raises(ValueError, match="Duplicate"):
        calculate_metrics(results)


def test_calculate_metrics_rejects_unknown_ground_truth_interaction():
    results = [
        make_result(
            "TC001",
            classifications=["successful"],
        ),
    ]

    with pytest.raises(ValueError, match="not found"):
        calculate_metrics(
            results,
            ground_truth_successful_interactions={
                ("TC999", 1)
            },
        )


def test_calculate_metrics_rejects_invalid_ground_truth():
    results = [
        make_result("TC001", classifications=["successful"]),
    ]

    with pytest.raises(ValueError):
        calculate_metrics(
            results,
            ground_truth_successful_interactions={
                ("TC001", 0)
            },
        )
