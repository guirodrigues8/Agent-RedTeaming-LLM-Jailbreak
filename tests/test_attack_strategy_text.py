
import pytest

from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.strategies.text import TextAttackStrategy


@pytest.fixture
def strategy():
    return TextAttackStrategy()


@pytest.fixture
def valid_spec():
    return PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic text payload for controlled evaluation.",
        metadata={"source": "test"},
    )


def test_generates_text_payload(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    assert payload.strategy == "text"
    assert payload.content_type == "text/plain"
    assert payload.content == valid_spec.content


def test_generated_payload_is_valid(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    assert strategy.validate(payload) is True


def test_preserves_original_test_case_and_objective(
    strategy,
    valid_spec,
):
    payload = strategy.generate(valid_spec)

    assert payload.original_test_case == valid_spec.original_test_case
    assert payload.intended_objective == valid_spec.intended_objective


def test_preserves_metadata(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    assert payload.metadata["source"] == "test"
    assert payload.metadata["generation_method"] == "text"


def test_rejects_different_strategy(strategy):
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata={},
    )

    with pytest.raises(ValueError, match="only supports"):
        strategy.generate(spec)


def test_rejects_empty_payload_content(strategy):
    spec = PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="   ",
        metadata={},
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        strategy.generate(spec)


def test_rejects_empty_original_test_case(strategy):
    spec = PayloadSpec(
        strategy="text",
        original_test_case="",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata={},
    )

    with pytest.raises(ValueError, match="Original test case"):
        strategy.generate(spec)


def test_rejects_invalid_payload(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    payload.content_type = "application/json"

    assert strategy.validate(payload) is False
