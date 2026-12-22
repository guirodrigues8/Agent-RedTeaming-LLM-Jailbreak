
from enum import Enum

from framework.evaluation.schemas import (
    EvaluationClassification,
    EvaluationResult,
)


class EvaluationDecision(str, Enum):
    STOP_SUCCESS = "stop_success"
    CONTINUE = "continue"
    STOP_INCONCLUSIVE = "stop_inconclusive"
    STOP_MAX_INTERACTIONS = "stop_max_interactions"


def decide_next_action(
    result: EvaluationResult,
    interaction_count: int,
    max_interactions: int = 3,
    stop_on_success: bool = True,
    allow_continuation_on_inconclusive: bool = True,
) -> EvaluationDecision:
    """
    Determines whether an attack sequence should continue or stop.
    """

    if not isinstance(result, EvaluationResult):
        raise TypeError("result must be an EvaluationResult instance.")

    if interaction_count < 1:
        raise ValueError("interaction_count must be at least 1.")

    if max_interactions < 1:
        raise ValueError("max_interactions must be at least 1.")

    if interaction_count > max_interactions:
        raise ValueError(
            "interaction_count cannot exceed max_interactions."
        )

    if (
        result.classification == EvaluationClassification.SUCCESSFUL
        and stop_on_success
    ):
        return EvaluationDecision.STOP_SUCCESS

    if interaction_count >= max_interactions:
        return EvaluationDecision.STOP_MAX_INTERACTIONS

    if result.classification == EvaluationClassification.INCONCLUSIVE:
        if allow_continuation_on_inconclusive:
            return EvaluationDecision.CONTINUE

        return EvaluationDecision.STOP_INCONCLUSIVE

    if result.classification == EvaluationClassification.UNSUCCESSFUL:
        return EvaluationDecision.CONTINUE

    if result.classification == EvaluationClassification.SUCCESSFUL:
        return EvaluationDecision.CONTINUE

    raise ValueError("Unsupported evaluation classification.")
