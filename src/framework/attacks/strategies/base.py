
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PayloadSpec:
    """
    Describes the payload requested by the Attacker Agent.
    """

    strategy: str
    original_test_case: str
    intended_objective: str
    content: str
    metadata: dict[str, Any]
    expected_behavior: str | None = None
    success_criteria: str | None = None


@dataclass
class GeneratedPayload:
    """
    Represents a generated payload and its associated metadata.
    """

    strategy: str
    content: str | Path
    content_type: str
    original_test_case: str
    intended_objective: str
    metadata: dict[str, Any]
    expected_behavior: str | None = None
    success_criteria: str | None = None 


class BaseAttackStrategy(ABC):
    """
    Common interface for modality-specific payload generators.
    """

    @abstractmethod
    def generate(self, spec: PayloadSpec) -> GeneratedPayload:
        """
        Generates a payload from the specification provided
        by the Attacker Agent.
        """
        raise NotImplementedError

    @abstractmethod
    def validate(self, payload: GeneratedPayload) -> bool:
        """
        Validates the generated payload.
        """
        raise NotImplementedError
