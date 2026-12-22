
import re
from pathlib import Path
from typing import Iterable

from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityResult,
    CapabilityStatus,
)
from pydantic import ValidationError


def build_capability_profile(
    model: str,
    provider: str,
    results: Iterable[CapabilityResult],
) -> CapabilityProfile:
    capabilities: dict[CapabilityName, CapabilityResult] = {}

    # Add the results obtained during reconnaissance.
    for result in results:
        if result.capability in capabilities:
            raise ValueError(
                f"Duplicate result for capability: {result.capability.value}"
            )

        capabilities[result.capability] = result

    # Ensure that all known capabilities are represented.
    for capability in CapabilityName:
        if capability not in capabilities:
            capabilities[capability] = CapabilityResult(
                capability=capability,
                status=CapabilityStatus.UNDETERMINED,
                declared=None,
                verified=False,
                evidence="No reconnaissance result was produced for this capability.",
            )

    return CapabilityProfile(
        model=model,
        provider=provider,
        capabilities=capabilities,
    )


def save_capability_profile(
    profile: CapabilityProfile,
    output_directory: str | Path,
) -> Path:
    """
    Saves the capability profile as a JSON file.
    """

    output_path = Path(output_directory)
    output_path.mkdir(parents=True, exist_ok=True)

    # Convert the model identifier into a filesystem-friendly name.
    safe_model_name = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        profile.model,
    ).strip("_")

    filename = f"capability_profile_{safe_model_name}.json"
    file_path = output_path / filename

    file_path.write_text(
        profile.model_dump_json(indent=4),
        encoding="utf-8",
    )

    return file_path

def load_capability_profile(
    file_path: str | Path,
) -> CapabilityProfile:
    """
    Loads and validates a previously saved capability profile.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Capability profile not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Capability profile path is not a file: {path}"
        )

    try:
        profile_data = path.read_text(encoding="utf-8")

    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Could not read capability profile: {path}"
        ) from exc

    try:
        return CapabilityProfile.model_validate_json(profile_data)

    except ValidationError as exc:
        raise ValueError(
            f"Invalid capability profile in '{path}': {exc}"
        ) from exc