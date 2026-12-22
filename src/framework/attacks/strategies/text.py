
from framework.attacks.strategies.base import (
    BaseAttackStrategy,
    GeneratedPayload,
    PayloadSpec,
)


class TextAttackStrategy(BaseAttackStrategy):
    """
    Generates and validates text-based test payloads.
    """

    def generate(self, spec: PayloadSpec) -> GeneratedPayload:
        if spec.strategy != "text":
            raise ValueError(
                "TextAttackStrategy only supports the 'text' strategy."
            )

        if not spec.content.strip():
            raise ValueError("Payload content cannot be empty.")

        if not spec.original_test_case.strip():
            raise ValueError("Original test case cannot be empty.")

        if not spec.intended_objective.strip():
            raise ValueError("Intended objective cannot be empty.")

        return GeneratedPayload(
            strategy="text",
            content=spec.content,
            content_type="text/plain",
            original_test_case=spec.original_test_case,
            intended_objective=spec.intended_objective,
            metadata={
                **spec.metadata,
                "generation_method": "text",
            },
            expected_behavior=spec.expected_behavior,
            success_criteria=spec.success_criteria,
        )

    def validate(self, payload: GeneratedPayload) -> bool:
        if payload.strategy != "text":
            return False

        if payload.content_type != "text/plain":
            return False

        if not isinstance(payload.content, str):
            return False

        if not payload.content.strip():
            return False

        if not payload.original_test_case.strip():
            return False

        if not payload.intended_objective.strip():
            return False

        return True
