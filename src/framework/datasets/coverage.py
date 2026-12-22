
from collections import Counter
from collections.abc import Sequence


class ExperimentalCoverageTracker:
    """
    Tracks experimental coverage across attack strategies.

    Coverage decreases as more test cases are executed
    using the same attack strategy.
    """

    def __init__(self) -> None:
        self._execution_counts: Counter[str] = Counter()

    def get_scores(
        self,
        strategy_names: Sequence[str],
    ) -> dict[str, float]:
        """
        Calculates coverage scores for the provided strategies.

        Strategies with fewer previous executions receive
        higher coverage scores.
        """

        if not strategy_names:
            raise ValueError("At least one strategy must be provided.")

        if len(strategy_names) != len(set(strategy_names)):
            raise ValueError("Duplicate strategy names are not allowed.")

        if any(
            not isinstance(name, str) or not name.strip()
            for name in strategy_names
        ):
            raise ValueError("Strategy names cannot be empty.")

        return {
            strategy: 1.0 / (1 + self._execution_counts[strategy])
            for strategy in strategy_names
        }

    def record_execution(self, strategy_name: str) -> None:
        """
        Records one completed test case for a strategy.

        Multiple interactions within the same attack sequence
        count as one executed test case.
        """

        if not isinstance(strategy_name, str) or not strategy_name.strip():
            raise ValueError("Strategy name cannot be empty.")

        self._execution_counts[strategy_name] += 1

    def get_execution_counts(self) -> dict[str, int]:
        """
        Returns a copy of the current execution counts.
        """

        return dict(self._execution_counts)
