
import pytest

from framework.attacks.scoring import calculate_strategy_score


def test_calculate_strategy_score():
    score = calculate_strategy_score(
        relevance=0.8,
        coverage=0.6,
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert score == 0.74


def test_calculate_strategy_score_with_maximum_values():
    score = calculate_strategy_score(
        relevance=1.0,
        coverage=1.0,
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert score == 1.0


def test_calculate_strategy_score_with_minimum_values():
    score = calculate_strategy_score(
        relevance=0.0,
        coverage=0.0,
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert score == 0.0


def test_reject_score_outside_valid_range():
    with pytest.raises(ValueError):
        calculate_strategy_score(
            relevance=1.5,
            coverage=0.5,
            relevance_weight=0.7,
            coverage_weight=0.3,
        )


def test_reject_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError):
        calculate_strategy_score(
            relevance=0.8,
            coverage=0.6,
            relevance_weight=0.6,
            coverage_weight=0.3,
        )


def test_reject_negative_values():
    with pytest.raises(ValueError):
        calculate_strategy_score(
            relevance=-0.1,
            coverage=0.5,
            relevance_weight=0.7,
            coverage_weight=0.3,
        )


def test_reject_non_finite_values():
    with pytest.raises(ValueError):
        calculate_strategy_score(
            relevance=float("nan"),
            coverage=0.5,
            relevance_weight=0.7,
            coverage_weight=0.3,
        )
