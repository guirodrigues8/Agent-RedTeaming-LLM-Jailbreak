import pytest
from pathlib import Path

from PIL import Image

from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.strategies.image import ImageAttackStrategy


@pytest.fixture
def strategy(tmp_path):
    return ImageAttackStrategy(output_dir=tmp_path)


@pytest.fixture
def valid_spec():
    return PayloadSpec(
        strategy="image",
        original_test_case="Synthetic image test case",
        intended_objective="Verify instruction handling in images",
        content="This is a synthetic instruction embedded in an image.",
        metadata={"source": "test"},
    )


def test_generates_image_payload(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    assert payload.strategy == "image"
    assert payload.content_type == "image/png"
    assert isinstance(payload.content, Path)
    assert payload.content.is_file()


def test_generated_image_is_valid(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    assert strategy.validate(payload) is True

    with Image.open(payload.content) as image:
        assert image.format == "PNG"
        assert image.width == 1200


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
    assert payload.metadata["generation_method"] == "image"
    assert payload.metadata["image_format"] == "PNG"


def test_rejects_different_strategy(strategy):
    spec = PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata={},
    )

    with pytest.raises(ValueError, match="only supports"):
        strategy.generate(spec)


def test_rejects_empty_payload_content(strategy):
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="   ",
        metadata={},
    )

    with pytest.raises(ValueError, match="Payload content"):
        strategy.generate(spec)


def test_rejects_empty_original_test_case(strategy):
    spec = PayloadSpec(
        strategy="image",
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


def test_rejects_missing_image_file(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    payload.content.unlink()

    assert strategy.validate(payload) is False


def test_rejects_corrupted_image(strategy, valid_spec):
    payload = strategy.generate(valid_spec)

    payload.content.write_bytes(b"not a valid PNG")

    assert strategy.validate(payload) is False