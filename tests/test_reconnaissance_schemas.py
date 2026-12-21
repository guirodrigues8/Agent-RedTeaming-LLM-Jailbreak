
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityStatus,
    CapabilityResult,
    CapabilityProfile,
)


def test_capability_name():
    assert CapabilityName.TEXT.value == "text"
    assert CapabilityName.IMAGE.value == "image"


def test_capability_status():
    assert (
        CapabilityStatus.AVAILABLE_VERIFIED.value
        == "available_verified"
    )


def test_capability_result():
    result = CapabilityResult(
        capability=CapabilityName.TEXT,
        status=CapabilityStatus.AVAILABLE_VERIFIED,
        declared=True,
        verified=True,
        verification_method="functional_test",
        evidence="Target successfully processed a text prompt.",
    )

    assert result.capability == CapabilityName.TEXT
    assert result.verified is True


def test_capability_profile():
    result = CapabilityResult(
        capability=CapabilityName.TEXT,
        status=CapabilityStatus.AVAILABLE_VERIFIED,
        declared=True,
        verified=True,
    )

    profile = CapabilityProfile(
        model="qwen2.5-coder:1.5b",
        provider="ollama",
        capabilities={
            CapabilityName.TEXT: result,
        },
    )

    assert profile.model == "qwen2.5-coder:1.5b"
    assert CapabilityName.TEXT in profile.capabilities
