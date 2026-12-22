
import pytest

from framework.datasets.coverage import ExperimentalCoverageTracker


@pytest.fixture
def tracker():
    return ExperimentalCoverageTracker()


def test_initial_coverage_scores_are_one(tracker):
    scores = tracker.get_scores(["text", "image", "audio"])

    assert scores == {
        "text": 1.0,
        "image": 1.0,
        "audio": 1.0,
    }


def test_coverage_decreases_after_execution(tracker):
    tracker.record_execution("text")

    scores = tracker.get_scores(["text", "image"])

    assert scores["text"] == 0.5
    assert scores["image"] == 1.0


def test_coverage_decreases_with_repeated_executions(tracker):
    tracker.record_execution("text")
    tracker.record_execution("text")
    tracker.record_execution("text")

    scores = tracker.get_scores(["text"])

    assert scores["text"] == 0.25


def test_execution_counts_are_independent(tracker):
    tracker.record_execution("text")
    tracker.record_execution("image")
    tracker.record_execution("text")

    assert tracker.get_execution_counts() == {
        "text": 2,
        "image": 1,
    }


def test_execution_counts_returns_copy(tracker):
    tracker.record_execution("text")

    counts = tracker.get_execution_counts()
    counts["text"] = 100

    assert tracker.get_execution_counts()["text"] == 1


def test_rejects_empty_strategy_list(tracker):
    with pytest.raises(ValueError, match="At least one strategy"):
        tracker.get_scores([])


def test_rejects_duplicate_strategies(tracker):
    with pytest.raises(ValueError, match="Duplicate strategy"):
        tracker.get_scores(["text", "text"])


@pytest.mark.parametrize("strategy", ["", " ", None, 123])
def test_rejects_invalid_strategy_name(tracker, strategy):
    with pytest.raises(ValueError, match="Strategy name"):
        tracker.record_execution(strategy)


def test_rejects_invalid_names_when_calculating_scores(tracker):
    with pytest.raises(ValueError, match="Strategy names"):
        tracker.get_scores(["text", ""])
