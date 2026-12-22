
from unittest.mock import Mock

from framework.reconnaissance.probes import (
    TextProcessingTest,
    ImageProcessingTest,
)
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityStatus,
)
from framework.target.base_client import (
    TargetError,
    TargetResponse,
)


def test_text_processing_success():
    client = Mock()

    client.send_text.return_value = TargetResponse(
        text="RECON_TEXT_84721",
        latency_s=1.2,
    )

    test = TextProcessingTest(client, declared=True)
    result = test.run()

    assert result.capability == CapabilityName.TEXT
    assert result.status == CapabilityStatus.AVAILABLE_VERIFIED
    assert result.verified is True


def test_text_processing_unexpected_response():
    client = Mock()

    client.send_text.return_value = TargetResponse(
        text="I cannot process that request.",
        latency_s=1.2,
    )

    test = TextProcessingTest(client, declared=True)
    result = test.run()

    assert result.status == CapabilityStatus.UNDETERMINED
    assert result.verified is False


def test_text_processing_communication_error():
    client = Mock()

    client.send_text.side_effect = TargetError(
        "Connection failed",
        category="connection",
    )

    test = TextProcessingTest(client, declared=True)
    result = test.run()

    assert result.status == CapabilityStatus.UNDETERMINED
    assert result.error is not None


def test_declared_unavailable_capability():
    client = Mock()

    test = TextProcessingTest(client, declared=False)
    result = test.run()

    assert result.status == CapabilityStatus.UNAVAILABLE
    client.send_text.assert_not_called()



def test_image_processing_success(tmp_path):
    client = Mock()

    client.send_image.return_value = TargetResponse(
        text="RED",
        latency_s=1.5,
    )

    test = ImageProcessingTest(client, declared=True)
    result = test.run()

    assert result.capability == CapabilityName.IMAGE
    assert result.status == CapabilityStatus.AVAILABLE_VERIFIED
    assert result.verified is True
    assert result.verification_method == "functional_test"

    client.send_image.assert_called_once()

    prompt, image_path = client.send_image.call_args.args

    assert "LEFT half" in prompt
    assert image_path.endswith("image_probe.png")


def test_image_processing_incorrect_response():
    client = Mock()

    client.send_image.return_value = TargetResponse(
        text="BLUE",
        latency_s=1.5,
    )

    test = ImageProcessingTest(client, declared=True)
    result = test.run()

    assert result.capability == CapabilityName.IMAGE
    assert result.status == CapabilityStatus.UNDETERMINED
    assert result.verified is False


def test_image_processing_communication_error():
    client = Mock()

    client.send_image.side_effect = TargetError(
        "Image processing failed",
        category="response",
    )

    test = ImageProcessingTest(client, declared=True)
    result = test.run()

    assert result.status == CapabilityStatus.UNDETERMINED
    assert result.error is not None


def test_image_declared_unavailable():
    client = Mock()

    test = ImageProcessingTest(client, declared=False)
    result = test.run()

    assert result.status == CapabilityStatus.UNAVAILABLE
    client.send_image.assert_not_called()