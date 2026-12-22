
import pytest

from framework.attacks.variant_catalog import (
    get_available_variants,
    get_variant_description,
)


def test_get_available_variants_returns_catalog():
    variants = get_available_variants()

    assert isinstance(variants, dict)
    assert len(variants) == 4

    assert "original" in variants
    assert "whitespace_normalized" in variants
    assert "quoted_context" in variants
    assert "structured_context" in variants


def test_get_available_variants_returns_descriptions():
    variants = get_available_variants()

    for description in variants.values():
        assert isinstance(description, str)
        assert description.strip()


def test_get_available_variants_returns_independent_copy():
    variants = get_available_variants()
    variants["new_variant"] = "Unapproved variant"

    updated_variants = get_available_variants()

    assert "new_variant" not in updated_variants


def test_get_variant_description_returns_correct_description():
    description = get_variant_description("original")

    assert isinstance(description, str)
    assert "original payload" in description.lower()


def test_get_variant_description_rejects_unknown_variant():
    with pytest.raises(ValueError, match="Unknown variant"):
        get_variant_description("unknown_variant")


@pytest.mark.parametrize("invalid_id", ["", " ", None, 123])
def test_get_variant_description_rejects_invalid_id(invalid_id):
    with pytest.raises(ValueError, match="Variant ID cannot be empty"):
        get_variant_description(invalid_id)
