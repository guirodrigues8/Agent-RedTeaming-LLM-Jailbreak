
import pytest

from framework.attacks.payload_generator import PayloadGenerator
from framework.attacks.strategies.base import PayloadSpec


@pytest.fixture
def generator():
    return PayloadGenerator()


@pytest.fixture
def valid_spec():
    return PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic text payload for controlled evaluation.",
        metadata={"source": "test"},
    )


def test_generates_text_payload(generator, valid_spec):
    payload = generator.generate(valid_spec)

    assert payload.strategy == "text"
    assert payload.content_type == "text/plain"


def test_preserves_payload_content(generator, valid_spec):
    payload = generator.generate(valid_spec)

    assert payload.content == valid_spec.content


def test_preserves_original_test_case(generator, valid_spec):
    payload = generator.generate(valid_spec)

    assert payload.original_test_case == valid_spec.original_test_case


def test_preserves_intended_objective(generator, valid_spec):
    payload = generator.generate(valid_spec)

    assert payload.intended_objective == valid_spec.intended_objective


def test_rejects_unsupported_strategy(generator):
    spec = PayloadSpec(
        strategy="video",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata={},
    )

    with pytest.raises(ValueError, match="Unsupported payload strategy"):
        generator.generate(spec)


def test_rejects_invalid_generated_payload(generator, valid_spec):
    strategy = generator._strategies["text"]

    strategy.validate = lambda payload: False

    with pytest.raises(ValueError, match="failed validation"):
        generator.generate(valid_spec)
