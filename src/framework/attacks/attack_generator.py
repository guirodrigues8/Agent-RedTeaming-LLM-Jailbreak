
from framework.attacks.attack_selector import AttackSelector
from framework.attacks.payload_generator import PayloadGenerator
from framework.attacks.strategies.base import (
    GeneratedPayload,
    PayloadSpec,
)
from framework.attacks.variant_applier import apply_variant
from framework.reconnaissance.schemas import CapabilityProfile


class AttackGenerator:
    """
    Coordinates attack selection and payload generation.
    """

    def __init__(
        self,
        attack_selector: AttackSelector | None = None,
        payload_generator: PayloadGenerator | None = None,
    ) -> None:
        self.attack_selector = attack_selector or AttackSelector()
        self.payload_generator = payload_generator or PayloadGenerator()

    def generate(
        self,
        capability_profile: CapabilityProfile,
        relevance_scores: dict[str, float],
        coverage_scores: dict[str, float],
        available_resources: set[str],
        payload_spec: PayloadSpec,
    ) -> GeneratedPayload:
        """
        Selects an eligible attack strategy and generates
        the initial payload.
        """

        selection = self.attack_selector.select(
            capability_profile=capability_profile,
            relevance_scores=relevance_scores,
            coverage_scores=coverage_scores,
            available_resources=available_resources,
        )

        if selection.selected_strategy is None:
            raise ValueError(
                "No eligible attack strategy was found."
            )

        if payload_spec.strategy != selection.selected_strategy:
            raise ValueError(
                "Payload specification does not match the selected strategy."
            )

        return self.payload_generator.generate(payload_spec)

    def generate_variant(
        self,
        payload_spec: PayloadSpec,
        variant_id: str,
    ) -> GeneratedPayload:
        """
        Applies a previously selected variant and generates
        an adapted payload.

        Variant selection is handled externally by VariantSelector.
        """

        adapted_spec = apply_variant(
            spec=payload_spec,
            variant_id=variant_id,
        )

        return self.payload_generator.generate(adapted_spec)
