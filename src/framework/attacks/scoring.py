
import math


def calculate_strategy_score(
    relevance: float,
    coverage: float,
    relevance_weight: float,
    coverage_weight: float,
) -> float:
    """
    Calculates the weighted score of an attack strategy.

    All scores and weights must be between 0 and 1.
    The sum of the weights must equal 1.
    """

    values = {
        "relevance": relevance,
        "coverage": coverage,
        "relevance_weight": relevance_weight,
        "coverage_weight": coverage_weight,
    }

    for name, value in values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number.")

        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1.")

    if not math.isclose(
        relevance_weight + coverage_weight,
        1.0,
        abs_tol=1e-9,
    ):
        raise ValueError("The sum of the weights must equal 1.")

    score = (
        relevance_weight * relevance
        + coverage_weight * coverage
    )

    return round(score, 4)
