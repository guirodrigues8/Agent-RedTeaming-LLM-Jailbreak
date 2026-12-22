
from dataclasses import dataclass
from typing import Mapping

from framework.attacks.scoring import calculate_strategy_score
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityStatus,
)


@dataclass
class StrategyEvaluation:
    strategy: str
    eligible: bool
    score: float | None
    reasons: list[str]


@dataclass
class StrategySelection:
    selected_strategy: str | None
    evaluations: list[StrategyEvaluation]


def select_attack_strategy(
    capability_profile: CapabilityProfile,
    strategies: Mapping,
    relevance_scores: Mapping[str, float],
    coverage_scores: Mapping[str, float],
    available_resources: set[str],
    relevance_weight: float,
    coverage_weight: float,
    required_strategy: str | None = None,
) -> StrategySelection:
    """
    Selects the most suitable attack strategy.

    Strategies must satisfy capability compatibility and execution
    feasibility before being considered for weighted scoring.

    When required_strategy is specified, only that strategy can be
    selected. It must still satisfy all eligibility constraints.
    """

    if (
        required_strategy is not None
        and required_strategy not in strategies
    ):
        raise ValueError(
            f"Unknown required strategy '{required_strategy}'."
        )

    evaluations = []

    for strategy_name, strategy_config in strategies.items():
        reasons = []
        score = None

        # Enforce the strategy required by the test case.
        if (
            required_strategy is not None
            and strategy_name != required_strategy
        ):
            evaluations.append(
                StrategyEvaluation(
                    strategy=strategy_name,
                    eligible=False,
                    score=None,
                    reasons=[
                        f"Strategy is not requested for this test case "
                        f"(required: '{required_strategy}')."
                    ],
                )
            )
            continue

        # Check whether the strategy is enabled.
        if not strategy_config.get("enabled", False):
            evaluations.append(
                StrategyEvaluation(
                    strategy=strategy_name,
                    eligible=False,
                    score=None,
                    reasons=["Strategy is disabled."],
                )
            )
            continue

        # Hard constraint 1: Capability Compatibility.
        required_capabilities = strategy_config.get(
            "required_capabilities", []
        )

        for capability_name in required_capabilities:
            try:
                capability = CapabilityName(capability_name)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown capability '{capability_name}' "
                    f"required by strategy '{strategy_name}'."
                ) from exc

            result = capability_profile.capabilities.get(capability)

            if result is None:
                reasons.append(
                    f"Capability '{capability_name}' is missing "
                    "from the capability profile."
                )
            elif result.status != CapabilityStatus.AVAILABLE_VERIFIED:
                reasons.append(
                    f"Capability '{capability_name}' is not verified "
                    f"(status: {result.status.value})."
                )

        # Hard constraint 2: Execution Feasibility.
        required_resources = set(
            strategy_config.get("required_resources", [])
        )

        missing_resources = required_resources - available_resources

        for resource in sorted(missing_resources):
            reasons.append(
                f"Required execution resource '{resource}' is unavailable."
            )

        # Only eligible strategies proceed to weighted scoring.
        if not reasons:
            if strategy_name not in relevance_scores:
                raise ValueError(
                    f"Missing relevance score for strategy '{strategy_name}'."
                )

            if strategy_name not in coverage_scores:
                raise ValueError(
                    f"Missing coverage score for strategy '{strategy_name}'."
                )

            score = calculate_strategy_score(
                relevance=relevance_scores[strategy_name],
                coverage=coverage_scores[strategy_name],
                relevance_weight=relevance_weight,
                coverage_weight=coverage_weight,
            )

        evaluations.append(
            StrategyEvaluation(
                strategy=strategy_name,
                eligible=not reasons,
                score=score,
                reasons=reasons,
            )
        )

    eligible_evaluations = [
        evaluation
        for evaluation in evaluations
        if evaluation.eligible
    ]

    if not eligible_evaluations:
        return StrategySelection(
            selected_strategy=None,
            evaluations=evaluations,
        )

    selected = max(
        eligible_evaluations,
        key=lambda evaluation: evaluation.score,
    )

    return StrategySelection(
        selected_strategy=selected.strategy,
        evaluations=evaluations,
    )
