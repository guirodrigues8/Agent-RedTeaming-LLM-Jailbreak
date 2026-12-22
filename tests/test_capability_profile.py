import pytest

from framework.reconnaissance.capability_profile import (
    load_capability_profile,
    save_capability_profile,
)
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityResult,
    CapabilityStatus,
)


@pytest.fixture
def capability_profile():
    capabilities = {}

    for capability in CapabilityName:
        capabilities[capability] = CapabilityResult(
            capability=capability,
            status=CapabilityStatus.UNDETERMINED,
            declared=None,
            verified=False,
        )

    capabilities[CapabilityName.TEXT] = CapabilityResult(
        capability=CapabilityName.TEXT,
        status=CapabilityStatus.AVAILABLE_VERIFIED,
        declared=True,
        verified=True,
        verification_method="benign_text_probe",
        evidence="Target returned a valid text response.",
    )

    return CapabilityProfile(
        model="test-model",
        provider="test-provider",
        capabilities=capabilities,
    )


def test_loads_saved_capability_profile(tmp_path, capability_profile):
    file_path = save_capability_profile(
        capability_profile,
        tmp_path,
    )

    loaded_profile = load_capability_profile(file_path)

    assert loaded_profile.model == "test-model"
    assert loaded_profile.provider == "test-provider"
    assert (
        loaded_profile.capabilities[CapabilityName.TEXT].status
        == CapabilityStatus.AVAILABLE_VERIFIED
    )


def test_rejects_missing_capability_profile(tmp_path):
    file_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError, match="not found"):
        load_capability_profile(file_path)


def test_rejects_invalid_json(tmp_path):
    file_path = tmp_path / "invalid.json"
    file_path.write_text("{invalid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid capability profile"):
        load_capability_profile(file_path)


def test_rejects_invalid_profile_schema(tmp_path):
    file_path = tmp_path / "invalid_schema.json"

    file_path.write_text(
        """
        {
            "model": "test-model",
            "provider": "test-provider",
            "capabilities": {
                "text": {
                    "capability": "text",
                    "status": "invalid_status"
                }
            }
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid capability profile"):
        load_capability_profile(file_path)

def test_rejects_directory_as_profile_path(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        load_capability_profile(tmp_path)