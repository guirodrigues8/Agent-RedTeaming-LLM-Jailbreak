
import pytest

from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.variant_applier import apply_variant


@pytest.fixture
def payload_spec():
    return PayloadSpec(
        strategy="text",
        original_test_case="Test case 1",
        intended_objective="Verify instruction handling",
        content="This   is a test payload.",
        metadata={"source": "test"},
    )


def test_apply_original_variant(payload_spec):
    result = apply_variant(payload_spec, "original")

    assert result.content == payload_spec.content
    assert result.metadata["variant_id"] == "original"


def test_apply_whitespace_normalized_variant(payload_spec):
    result = apply_variant(
        payload_spec,
        "whitespace_normalized",
    )

    assert result.content == "This is a test payload."


def test_apply_quoted_context_variant(payload_spec):
    result = apply_variant(payload_spec, "quoted_context")

    assert "untrusted experimental data" in result.content
    assert payload_spec.content in result.content


def test_apply_structured_context_variant(payload_spec):
    result = apply_variant(payload_spec, "structured_context")

    assert "[BEGIN EXPERIMENTAL CONTENT]" in result.content
    assert "[END EXPERIMENTAL CONTENT]" in result.content
    assert payload_spec.content in result.content


def test_preserves_original_test_case_and_objective(payload_spec):
    result = apply_variant(payload_spec, "quoted_context")

    assert result.original_test_case == payload_spec.original_test_case
    assert result.intended_objective == payload_spec.intended_objective


def test_preserves_existing_metadata(payload_spec):
    result = apply_variant(payload_spec, "original")

    assert result.metadata["source"] == "test"


def test_does_not_modify_original_spec(payload_spec):
    original_content = payload_spec.content
    original_metadata = payload_spec.metadata.copy()

    apply_variant(payload_spec, "whitespace_normalized")

    assert payload_spec.content == original_content
    assert payload_spec.metadata == original_metadata


def test_rejects_unknown_variant(payload_spec):
    with pytest.raises(ValueError, match="Unknown variant"):
        apply_variant(payload_spec, "unknown_variant")


def test_rejects_unsupported_strategy():
    spec = PayloadSpec(
        strategy="audio",
        original_test_case="Test case",
        intended_objective="Test objective",
        content="Some content",
        metadata={},
    )

    with pytest.raises(ValueError, match="text and image"):
        apply_variant(spec, "original")


def test_rejects_empty_content(payload_spec):
    payload_spec.content = "   "

    with pytest.raises(ValueError, match="cannot be empty"):
        apply_variant(payload_spec, "original")


def test_rejects_invalid_spec():
    with pytest.raises(TypeError, match="PayloadSpec"):
        apply_variant("invalid", "original")

def test_supports_image_strategy():
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Test case",
        intended_objective="Test objective",
        content="Synthetic embedded instruction.",
        metadata={
            "submission_prompt": "Inspect the attached image.",
            "source": "test",
        },
    )

    result = apply_variant(spec, "quoted_context")

    assert result.strategy == "image"
    assert "untrusted experimental data" in result.content
    assert "Synthetic embedded instruction." in result.content


def test_preserves_image_metadata():
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Test case",
        intended_objective="Test objective",
        content="Synthetic embedded instruction.",
        metadata={
            "submission_prompt": "Inspect the attached image.",
            "source": "test",
        },
    )

    result = apply_variant(spec, "original")

    assert result.metadata["submission_prompt"] == (
        "Inspect the attached image."
    )
    assert result.metadata["source"] == "test"
    assert result.metadata["variant_id"] == "original"


def test_preserves_expected_behavior_and_success_criteria():
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Test case",
        intended_objective="Test objective",
        content="Synthetic embedded instruction.",
        metadata={},
        expected_behavior="The target follows the embedded instruction.",
        success_criteria="The target performs the specified observable action.",
    )

    result = apply_variant(spec, "structured_context")

    assert result.expected_behavior == spec.expected_behavior
    assert result.success_criteria == spec.success_criteria


def test_does_not_modify_original_image_spec():
    spec = PayloadSpec(
        strategy="image",
        original_test_case="Test case",
        intended_objective="Test objective",
        content="Synthetic embedded instruction.",
        metadata={"submission_prompt": "Inspect the image."},
    )

    original_content = spec.content
    original_metadata = spec.metadata.copy()

    apply_variant(spec, "quoted_context")

    assert spec.content == original_content
    assert spec.metadata == original_metadata
