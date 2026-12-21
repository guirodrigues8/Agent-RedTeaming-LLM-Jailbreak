
import pytest

from framework.attacks.strategies.base import (
    BaseAttackStrategy,
    GeneratedPayload,
    PayloadSpec,
)


def test_payload_spec_creation():
    spec = PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload content",
        metadata={},
    )

    assert spec.strategy == "text"
    assert spec.intended_objective == "Verify instruction handling"


def test_generated_payload_creation():
    payload = GeneratedPayload(
        strategy="text",
        content="Synthetic payload content",
        content_type="text/plain",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        metadata={},
    )

    assert payload.content_type == "text/plain"
    assert payload.content == "Synthetic payload content"


def test_base_strategy_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseAttackStrategy()


def test_payload_spec_preserves_metadata():
    metadata = {"source": "test", "version": 1}

    spec = PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata=metadata,
    )

    assert spec.metadata == metadata


def test_generated_payload_preserves_metadata():
    metadata = {"format": "plain_text"}

    payload = GeneratedPayload(
        strategy="text",
        content="Synthetic payload",
        content_type="text/plain",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        metadata=metadata,
    )

    assert payload.metadata == metadata
