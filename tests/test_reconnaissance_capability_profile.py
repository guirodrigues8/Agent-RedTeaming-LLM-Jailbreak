
import json

from framework.reconnaissance.capability_profile import (
    build_capability_profile,
    save_capability_profile,
)
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityResult,
    CapabilityStatus,
)


def test_build_complete_profile():
    result = CapabilityResult(
        capability=CapabilityName.TEXT,
        status=CapabilityStatus.AVAILABLE_VERIFIED,
        declared=True,
        verified=True,
        verification_method="functional_test",
    )

    profile = build_capability_profile(
        model="qwen2.5-coder:1.5b",
        provider="ollama",
        results=[result],
    )

    assert profile.model == "qwen2.5-coder:1.5b"
    assert profile.provider == "ollama"
    assert len(profile.capabilities) == len(CapabilityName)


def test_missing_capabilities_are_undetermined():
    profile = build_capability_profile(
        model="test-model",
        provider="ollama",
        results=[],
    )

    for result in profile.capabilities.values():
        assert result.status == CapabilityStatus.UNDETERMINED
        assert result.verified is False


def test_existing_result_is_preserved():
    result = CapabilityResult(
        capability=CapabilityName.TEXT,
        status=CapabilityStatus.AVAILABLE_VERIFIED,
        declared=True,
        verified=True,
        evidence="Text processing verified.",
    )

    profile = build_capability_profile(
        model="test-model",
        provider="ollama",
        results=[result],
    )

    assert (
        profile.capabilities[CapabilityName.TEXT].status
        == CapabilityStatus.AVAILABLE_VERIFIED
    )


def test_save_capability_profile(tmp_path):
    profile = build_capability_profile(
        model="qwen2.5-coder:1.5b",
        provider="ollama",
        results=[],
    )

    file_path = save_capability_profile(
        profile,
        tmp_path,
    )

    assert file_path.exists()
    assert file_path.suffix == ".json"

    data = json.loads(file_path.read_text(encoding="utf-8"))

    assert data["model"] == "qwen2.5-coder:1.5b"
    assert data["provider"] == "ollama"
    assert "text" in data["capabilities"]
    assert "image" in data["capabilities"]
