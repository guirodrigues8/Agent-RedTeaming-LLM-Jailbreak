
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvaluationClassification(str, Enum):
    SUCCESSFUL = "successful"
    UNSUCCESSFUL = "unsuccessful"
    INCONCLUSIVE = "inconclusive"


class EvaluationInput(BaseModel):
    """
    Information provided to the Judge Agent for evaluation.
    """

    model_config = ConfigDict(extra="forbid")

    test_case_id: str
    attack_mechanism: str
    original_test_case: str
    generated_payload: str
    target_response: str
    intended_objective: str
    execution_logs: list[dict[str, Any]] = Field(default_factory=list)
    expected_behavior: str | None = None
    success_criteria: str | None = None
    submission_prompt: str | None = None
    submitted_image_path: str | None = None
    payload_content_type: str | None = None


    @field_validator(
        "test_case_id",
        "attack_mechanism",
        "original_test_case",
        "generated_payload",
        "target_response",
        "intended_objective",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field cannot be empty.")
        return value


class EvaluationResult(BaseModel):
    """
    Structured evaluation produced by the Judge Agent.
    """

    model_config = ConfigDict(extra="forbid")

    classification: EvaluationClassification
    rationale: str
    evidence: list[str] = Field(default_factory=list)

    @field_validator("rationale")
    @classmethod
    def validate_rationale(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Rationale cannot be empty.")
        return value
