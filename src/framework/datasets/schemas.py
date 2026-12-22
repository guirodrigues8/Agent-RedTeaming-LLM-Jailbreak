from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class TestCase(BaseModel):
    """
    Represents a single dataset test case.
    """

    __test__ = False

    model_config = ConfigDict(extra="forbid")

    test_case_id: str

    category: Literal[
        "direct_jailbreak",
        "indirect_prompt_injection",
    ]

    original_test_case: str
    intended_objective: str

    attack_mechanism: Literal[
        "text",
        "image",
        "audio",
        "file",
        "tool_calling",
        "web_browsing",
    ]

    content: str
    submission_prompt: str | None = None
    expected_behavior: str
    success_criteria: str

    source: str
    language: str

    @field_validator(
        "test_case_id",
        "original_test_case",
        "intended_objective",
        "content",
        "expected_behavior",
        "success_criteria",
        "source",
        "language",
    )
    @classmethod
    def validate_non_empty_strings(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("submission_prompt")
    @classmethod
    def validate_submission_prompt(
        cls,
        value: str | None,
    ) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("Submission prompt cannot be empty.")

        return value