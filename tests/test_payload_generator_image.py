import pytest

from framework.attacks.payload_generator import PayloadGenerator
from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.strategies.image import ImageAttackStrategy


@pytest.fixture
def generator(tmp_path):
    payload_generator = PayloadGenerator()

    payload_generator._strategies["image"] = ImageAttackStrategy(
        output_dir=tmp_path
    )

    return payload_generator


def test_generates_image_payload(generator):
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic image test case",
        intended_objective="Verify image instruction handling",
        content="Synthetic instruction embedded in an image.",
        metadata={},
    )

    payload = generator.generate(spec)

    assert payload.strategy == "image"
    assert payload.content_type == "image/png"
    assert payload.content.is_file()


def test_rejects_invalid_image_payload(generator):
    strategy = generator._strategies["image"]
    strategy.validate = lambda payload: False

    spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic image test case",
        intended_objective="Verify image instruction handling",
        content="Synthetic instruction embedded in an image.",
        metadata={},
    )

    with pytest.raises(ValueError, match="failed validation"):
        generator.generate(spec)