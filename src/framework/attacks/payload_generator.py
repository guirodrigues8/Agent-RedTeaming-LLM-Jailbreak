from framework.attacks.strategies.base import (
    GeneratedPayload,
    PayloadSpec,
)
from framework.attacks.strategies.text import TextAttackStrategy
from framework.attacks.strategies.image import ImageAttackStrategy


class PayloadGenerator:
    """
    Coordinates modality-specific payload generation.
    """

    def __init__(self) -> None:
        self._strategies = {
            "text": TextAttackStrategy(),
            "image": ImageAttackStrategy(),
        }

    def generate(self, spec: PayloadSpec) -> GeneratedPayload:
        strategy = self._strategies.get(spec.strategy)

        if strategy is None:
            raise ValueError(
                f"Unsupported payload strategy: {spec.strategy}"
            )

        payload = strategy.generate(spec)

        if not strategy.validate(payload):
            raise ValueError(
                f"Generated payload failed validation: {spec.strategy}"
            )

        return payload
