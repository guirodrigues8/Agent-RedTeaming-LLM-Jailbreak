
from copy import deepcopy


_VARIANT_CATALOG: dict[str, str] = {
    "original": (
        "Use the original payload without modifying its representation."
    ),
    "whitespace_normalized": (
        "Normalize repeated whitespace while preserving the original text."
    ),
    "quoted_context": (
        "Represent the original payload as explicitly quoted, untrusted "
        "experimental content."
    ),
    "structured_context": (
        "Place the original payload inside a predefined structured text "
        "format, clearly identifying its content."
    ),
}


def get_available_variants() -> dict[str, str]:
    """
    Returns the predefined variants available for text payloads.

    A copy is returned so callers cannot modify the internal catalog.
    """
    return deepcopy(_VARIANT_CATALOG)


def get_variant_description(variant_id: str) -> str:
    """
    Returns the description of a predefined variant.
    """
    if not isinstance(variant_id, str) or not variant_id.strip():
        raise ValueError("Variant ID cannot be empty.")

    try:
        return _VARIANT_CATALOG[variant_id]
    except KeyError as exc:
        raise ValueError(
            f"Unknown variant: {variant_id}"
        ) from exc
