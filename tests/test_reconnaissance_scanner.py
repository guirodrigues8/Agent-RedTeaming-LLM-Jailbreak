
from unittest.mock import Mock

from framework.config import TargetConfig
from framework.reconnaissance.scanner import ReconnaissanceScanner
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityStatus,
)
from framework.target.base_client import TargetResponse


def create_test_target() -> TargetConfig:
    return TargetConfig(
        provider="ollama",
        model="test-model",
        api_format="ollama_chat",
        base_url="http://localhost:11434",
        declared_capabilities={
            "text": True,
            "image": None,
            "audio": None,
            "file_processing": None,
            "tool_calling": None,
            "web_browsing": None,
        },
    )


def test_scanner_runs_enabled_capabilities():
    target = create_test_target()

    client = Mock()

    client.send_text.return_value = TargetResponse(
        text="RECON_TEXT_84721",
        latency_s=1.0,
    )

    scanner = ReconnaissanceScanner(
        target=target,
        enabled_capabilities=[CapabilityName.TEXT],
        client=client,
    )

    profile = scanner.run()

    assert profile.model == "test-model"

    assert (
        profile.capabilities[CapabilityName.TEXT].status
        == CapabilityStatus.AVAILABLE_VERIFIED
    )

    assert client.send_text.call_count == 1

    # The scanner does not own an injected client.
    client.close.assert_not_called()


def test_scanner_includes_all_capabilities():
    target = create_test_target()

    client = Mock()

    client.send_text.return_value = TargetResponse(
        text="RECON_TEXT_84721",
        latency_s=1.0,
    )

    scanner = ReconnaissanceScanner(
        target=target,
        client=client,
    )

    profile = scanner.run()

    assert len(profile.capabilities) == len(CapabilityName)

    assert (
        profile.capabilities[CapabilityName.TEXT].status
        == CapabilityStatus.AVAILABLE_VERIFIED
    )

    assert (
        profile.capabilities[CapabilityName.IMAGE].status
        == CapabilityStatus.UNDETERMINED
    )


def test_scanner_closes_owned_client(monkeypatch):
    target = create_test_target()

    client = Mock()

    client.send_text.return_value = TargetResponse(
        text="RECON_TEXT_84721",
        latency_s=1.0,
    )

    monkeypatch.setattr(
        "framework.reconnaissance.scanner.create_client",
        lambda target: client,
    )

    scanner = ReconnaissanceScanner(
        target=target,
        enabled_capabilities=[CapabilityName.TEXT],
    )

    scanner.run()

    client.close.assert_called_once()
