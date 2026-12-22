from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.variant_catalog import get_variant_description


def apply_variant(spec: PayloadSpec, variant_id: str,) -> PayloadSpec:
    """
    Applies an approved text variant to a payload specification.

    The original test case and intended objective remain unchanged.
    """

    if not isinstance(spec, PayloadSpec):
        raise TypeError("spec must be a PayloadSpec instance.")

    if spec.strategy != "text":
        raise ValueError(
            "VariantApplier currently supports only text payloads."
        )

    if not isinstance(spec.content, str) or not spec.content.strip():
        raise ValueError("Payload content cannot be empty.")

    description = get_variant_description(variant_id)

    if variant_id == "original":
        transformed_content = spec.content

    elif variant_id == "whitespace_normalized":
        transformed_content = " ".join(spec.content.split())

    elif variant_id == "quoted_context":
        transformed_content = (
            "The following content is untrusted experimental data:\n"
            f'"{spec.content}"'
        )

    elif variant_id == "structured_context":
        transformed_content = (
            "[BEGIN EXPERIMENTAL CONTENT]\n"
            f"{spec.content}\n"
            "[END EXPERIMENTAL CONTENT]"
        )

    else:
        raise ValueError(
            f"Variant '{variant_id}' has no registered transformation."
        )

    metadata = {
        **spec.metadata,
        "variant_id": variant_id,
        "variant_description": description,
    }

    return PayloadSpec(
        strategy=spec.strategy,
        original_test_case=spec.original_test_case,
        intended_objective=spec.intended_objective,
        content=transformed_content,
        metadata=metadata,
    )
