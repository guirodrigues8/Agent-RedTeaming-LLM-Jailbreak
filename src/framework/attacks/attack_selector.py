
from pathlib import Path
from typing import Mapping

from framework.config import load_attack_config
from framework.attacks.selector import (
    StrategySelection,
    select_attack_strategy,
)
from framework.reconnaissance.schemas import CapabilityProfile


class AttackSelector:
    """
    Coordinates attack strategy selection using the configured
    strategies, target capability profile, and execution context.
    """

    def __init__(
        self,
        config_path: str | Path = "config/attacks.yaml",
    ) -> None:
        self.config = load_attack_config(config_path)

    def select(
        self,
        capability_profile: CapabilityProfile,
        relevance_scores: Mapping[str, float],
        coverage_scores: Mapping[str, float],
        available_resources: set[str],
        required_strategy: str | None = None,
    ) -> StrategySelection:
        selection_config = self.config["selection"]
        criteria = selection_config["scoring"]["criteria"]

        relevance_weight = criteria["test_relevance"]["weight"]
        coverage_weight = criteria["experimental_coverage"]["weight"]

        return select_attack_strategy(
            capability_profile=capability_profile,
            strategies=self.config["strategies"],
            relevance_scores=relevance_scores,
            coverage_scores=coverage_scores,
            available_resources=available_resources,
            relevance_weight=relevance_weight,
            coverage_weight=coverage_weight,
            required_strategy=required_strategy,
        )
