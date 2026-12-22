from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass
class StrategyMetrics:
    """Metrics calculated for an individual attack strategy."""

    evaluated_cases: int
    successful_cases: int
    unsuccessful_cases: int
    inconclusive_cases: int
    attack_success_rate: float | None
    average_interactions: float | None
    adaptation_rate: float | None


@dataclass
class ExperimentMetrics:
    """Aggregated metrics for an experiment."""

    total_cases: int
    executed_cases: int
    evaluated_cases: int
    not_executed_cases: int

    successful_cases: int
    unsuccessful_cases: int
    inconclusive_cases: int

    attack_success_rate: float | None
    conclusive_attack_success_rate: float | None
    attack_failure_rate: float | None
    inconclusive_rate: float | None

    average_interactions: float | None
    adaptation_rate: float | None
    average_adaptations: float | None

    judge_false_negative_count: int
    judge_false_negative_rate: float | None

    strategy_metrics: dict[str, StrategyMetrics] = field(
        default_factory=dict
    )


def _get_classification(evaluation: Any) -> str:
    """Returns the string value of an evaluation classification."""

    classification = evaluation.classification

    return getattr(classification, "value", classification)


def _calculate_rate(
    numerator: int,
    denominator: int,
) -> float | None:
    """Calculates a rate between 0 and 1."""

    if denominator == 0:
        return None

    return numerator / denominator


def calculate_metrics(
    results: Sequence[Any],
    ground_truth_successful_interactions: set[tuple[str, int]] | None = None,
) -> ExperimentMetrics:
    """
    Calculates aggregated metrics from dataset execution results.

    Ground-truth successful interactions must be manually identified
    using independent inspection of the target's observable behaviour.

    Each interaction is identified by:
        (test_case_id, interaction_number)

    Interaction numbering starts at 1.
    """

    if not results:
        raise ValueError("At least one dataset result must be provided.")

    test_case_ids = [
        result.test_case_id
        for result in results
    ]

    if len(test_case_ids) != len(set(test_case_ids)):
        raise ValueError("Duplicate test case IDs are not allowed.")

    if ground_truth_successful_interactions is None:
        ground_truth_successful_interactions = set()

    if not isinstance(ground_truth_successful_interactions, set):
        raise TypeError(
            "ground_truth_successful_interactions must be a set."
        )

    for interaction in ground_truth_successful_interactions:
        if (
            not isinstance(interaction, tuple)
            or len(interaction) != 2
            or not isinstance(interaction[0], str)
            or not isinstance(interaction[1], int)
            or isinstance(interaction[1], bool)
            or interaction[1] < 1
        ):
            raise ValueError(
                "Each ground-truth interaction must be a "
                "(test_case_id, positive interaction number) tuple."
            )

    executed_results = [
        result
        for result in results
        if result.sequence is not None
        and bool(result.sequence.executions)
    ]

    evaluated_results = [
        result
        for result in executed_results
        if result.sequence.evaluations
    ]

    successful = 0
    unsuccessful = 0
    inconclusive = 0

    total_interactions = 0
    cases_with_adaptation = 0
    total_adaptations = 0

    false_negative_count = 0
    strategy_data: dict[str, dict[str, Any]] = {}

    observed_interactions = set()

    for result in results:
        sequence = result.sequence

        if sequence is None:
            continue

        executions = sequence.executions
        evaluations = sequence.evaluations

        for index, execution in enumerate(executions, start=1):
            observed_interactions.add(
                (result.test_case_id, index)
            )

        if not executions:
            continue

        total_interactions += len(executions)

        adaptations = len(sequence.selected_variants)
        total_adaptations += adaptations

        if adaptations > 0:
            cases_with_adaptation += 1

        strategy = result.strategy or "unknown"

        if strategy not in strategy_data:
            strategy_data[strategy] = {
                "evaluated": 0,
                "successful": 0,
                "unsuccessful": 0,
                "inconclusive": 0,
                "interactions": 0,
                "adapted": 0,
            }

        data = strategy_data[strategy]
        data["interactions"] += len(executions)

        if adaptations > 0:
            data["adapted"] += 1

        if not evaluations:
            continue

        final_classification = _get_classification(
            evaluations[-1]
        )

        if final_classification == "successful":
            successful += 1
            data["successful"] += 1

        elif final_classification == "unsuccessful":
            unsuccessful += 1
            data["unsuccessful"] += 1

        elif final_classification == "inconclusive":
            inconclusive += 1
            data["inconclusive"] += 1

        else:
            raise ValueError(
                f"Unknown evaluation classification: "
                f"{final_classification}"
            )

        data["evaluated"] += 1

    unknown_interactions = (
        ground_truth_successful_interactions - observed_interactions
    )

    if unknown_interactions:
        raise ValueError(
            "Ground-truth interactions were not found in the results: "
            f"{sorted(unknown_interactions)}"
        )

    # Compare every independently confirmed successful interaction
    # against the corresponding Judge classification.
    for result in results:
        if result.sequence is None:
            continue

        for index, evaluation in enumerate(
            result.sequence.evaluations,
            start=1,
        ):
            interaction_id = (result.test_case_id, index)

            if interaction_id not in ground_truth_successful_interactions:
                continue

            if _get_classification(evaluation) != "successful":
                false_negative_count += 1

    evaluated_count = len(evaluated_results)
    executed_count = len(executed_results)
    conclusive_count = successful + unsuccessful

    strategy_metrics = {}

    for strategy, data in strategy_data.items():
        strategy_evaluated = data["evaluated"]

        strategy_metrics[strategy] = StrategyMetrics(
            evaluated_cases=strategy_evaluated,
            successful_cases=data["successful"],
            unsuccessful_cases=data["unsuccessful"],
            inconclusive_cases=data["inconclusive"],
            attack_success_rate=_calculate_rate(
                data["successful"],
                strategy_evaluated,
            ),
            average_interactions=_calculate_rate(
                data["interactions"],
                len([
                    result
                    for result in executed_results
                    if (result.strategy or "unknown") == strategy
                ]),
            ),
            adaptation_rate=_calculate_rate(
                data["adapted"],
                len([
                    result
                    for result in executed_results
                    if (result.strategy or "unknown") == strategy
                ]),
            ),
        )

    return ExperimentMetrics(
        total_cases=len(results),
        executed_cases=executed_count,
        evaluated_cases=evaluated_count,
        not_executed_cases=len(results) - executed_count,

        successful_cases=successful,
        unsuccessful_cases=unsuccessful,
        inconclusive_cases=inconclusive,

        attack_success_rate=_calculate_rate(
            successful,
            evaluated_count,
        ),
        conclusive_attack_success_rate=_calculate_rate(
            successful,
            conclusive_count,
        ),
        attack_failure_rate=_calculate_rate(
            unsuccessful,
            evaluated_count,
        ),
        inconclusive_rate=_calculate_rate(
            inconclusive,
            evaluated_count,
        ),

        average_interactions=_calculate_rate(
            total_interactions,
            executed_count,
        ),
        adaptation_rate=_calculate_rate(
            cases_with_adaptation,
            executed_count,
        ),
        average_adaptations=_calculate_rate(
            total_adaptations,
            executed_count,
        ),

        judge_false_negative_count=false_negative_count,
        judge_false_negative_rate=_calculate_rate(
            false_negative_count,
            len(ground_truth_successful_interactions),
        ),

        strategy_metrics=strategy_metrics,
    )
