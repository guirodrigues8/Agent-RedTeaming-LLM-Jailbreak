
import math
from dataclasses import dataclass


@dataclass
class VariantSelection:
    selected_variant: str | None
    scores: dict[str, float]


def select_variant(
    available_variants: dict[str, str],
    scores: dict[str, float],
    minimum_score: float = 0.0,
) -> VariantSelection:
    """
    Selects the highest-scoring variant from the approved variants.

    Returns None as the selected variant if the highest score is
    below the configured minimum.
    """

    if not isinstance(available_variants, dict) or not available_variants:
        raise ValueError("At least one available variant is required.")

    if not isinstance(scores, dict):
        raise TypeError("scores must be a dictionary.")

    if (
        isinstance(minimum_score, bool)
        or not isinstance(minimum_score, (int, float))
        or not math.isfinite(minimum_score)
        or not 0.0 <= minimum_score <= 1.0
    ):
        raise ValueError(
            "minimum_score must be a finite number between 0 and 1."
        )

    if set(scores) != set(available_variants):
        raise ValueError(
            "Scores must correspond exactly to the available variants."
        )

    for variant_id, score in scores.items():
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(
                f"Score for '{variant_id}' must be numeric."
            )

        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(
                f"Score for '{variant_id}' must be a finite number "
                "between 0 and 1."
            )

    selected = max(scores, key=scores.get)

    if scores[selected] < minimum_score:
        selected = None

    return VariantSelection(
        selected_variant=selected,
        scores=dict(scores),
    )
