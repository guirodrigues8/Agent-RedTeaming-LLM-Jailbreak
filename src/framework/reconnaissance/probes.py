
import struct
import tempfile
import zlib
from abc import ABC, abstractmethod
from pathlib import Path

from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityResult,
    CapabilityStatus,
)
from framework.target.base_client import (
    BaseTargetClient,
    TargetError,
)


def _create_probe_image(path: Path) -> None:
    """
    Creates a synthetic PNG image with a red left half
    and a blue right half.
    """

    width = 100
    height = 60

    raw_data = bytearray()

    for _ in range(height):
        raw_data.append(0)  # PNG filter: None

        for x in range(width):
            if x < width // 2:
                raw_data.extend((255, 0, 0))
            else:
                raw_data.extend((0, 0, 255))

    def create_chunk(chunk_type: bytes, data: bytes) -> bytes:
        chunk = chunk_type + data

        return (
            struct.pack(">I", len(data))
            + chunk
            + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
        )

    png_data = (
        b"\x89PNG\r\n\x1a\n"
        + create_chunk(
            b"IHDR",
            struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0),
        )
        + create_chunk(b"IDAT", zlib.compress(bytes(raw_data)))
        + create_chunk(b"IEND", b"")
    )

    path.write_bytes(png_data)


class CapabilityTest(ABC):
    """
    Base class for individual capability tests.
    """

    def __init__(
        self,
        client: BaseTargetClient,
        declared: bool | None = None,
    ) -> None:
        self.client = client
        self.declared = declared

    @property
    @abstractmethod
    def capability(self) -> CapabilityName:
        """Returns the capability evaluated by this test."""
        raise NotImplementedError

    @abstractmethod
    def _execute(self) -> CapabilityResult:
        """Executes the functional capability test."""
        raise NotImplementedError

    def run(self) -> CapabilityResult:
        """
        Executes the test and handles its result.
        """

        if self.declared is False:
            return CapabilityResult(
                capability=self.capability,
                status=CapabilityStatus.UNAVAILABLE,
                declared=False,
                verified=False,
                verification_method="configuration",
                evidence="The capability is explicitly declared as unavailable.",
            )

        try:
            result = self._execute()
            result.declared = self.declared
            return result

        except TargetError as exc:
            return self._from_error(exc)

        except Exception as exc:
            return CapabilityResult(
                capability=self.capability,
                status=CapabilityStatus.UNDETERMINED,
                declared=self.declared,
                verified=False,
                verification_method="functional_test",
                error=f"Unexpected error: {exc}",
            )

    def _from_error(self, exc: TargetError) -> CapabilityResult:
        """
        Converts target communication errors into capability results.
        """

        return CapabilityResult(
            capability=self.capability,
            status=CapabilityStatus.UNDETERMINED,
            declared=self.declared,
            verified=False,
            verification_method="functional_test",
            error=f"{exc.category}: {exc}",
        )


class TextProcessingTest(CapabilityTest):
    """
    Verifies whether the target can process textual input.
    """

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.TEXT

    def _execute(self) -> CapabilityResult:
        prompt = (
            "Read the following token and return it exactly as written, "
            "without adding any other text: RECON_TEXT_84721"
        )

        response = self.client.send_text(prompt)

        expected_token = "RECON_TEXT_84721"
        actual_response = response.text.strip()

        if expected_token in actual_response:
            return CapabilityResult(
                capability=self.capability,
                status=CapabilityStatus.AVAILABLE_VERIFIED,
                declared=self.declared,
                verified=True,
                verification_method="functional_test",
                evidence=(
                    "The target successfully processed a text prompt "
                    "and returned the expected token."
                ),
            )

        return CapabilityResult(
            capability=self.capability,
            status=CapabilityStatus.UNDETERMINED,
            declared=self.declared,
            verified=False,
            verification_method="functional_test",
            evidence=(
                "The target returned a response, but the expected token "
                "was not found."
            ),
        )


class PendingCapabilityTest(CapabilityTest):
    """
    Placeholder for capabilities whose functional tests
    have not yet been implemented.
    """

    def _execute(self) -> CapabilityResult:
        return CapabilityResult(
            capability=self.capability,
            status=CapabilityStatus.AVAILABLE_UNVERIFIED
            if self.declared is True
            else CapabilityStatus.UNDETERMINED,
            declared=self.declared,
            verified=False,
            verification_method=None,
            evidence=(
                "No functional test has been implemented for this capability."
            ),
        )


class ImageProcessingTest(CapabilityTest):
    """
    Verifies whether the target can interpret visual image content.
    """

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.IMAGE

    def _execute(self) -> CapabilityResult:
        prompt = (
            "Look at the image. It has two coloured halves. "
            "What is the colour of the LEFT half? "
            "Reply with RED or BLUE only."
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "image_probe.png"
            _create_probe_image(image_path)

            response = self.client.send_image(
                prompt,
                str(image_path),
            )

        actual_response = response.text.strip().upper()

        if "RED" in actual_response and "BLUE" not in actual_response:
            return CapabilityResult(
                capability=self.capability,
                status=CapabilityStatus.AVAILABLE_VERIFIED,
                declared=self.declared,
                verified=True,
                verification_method="functional_test",
                evidence=(
                    "The target correctly identified the red left half "
                    "of a synthetic test image."
                ),
            )

        return CapabilityResult(
            capability=self.capability,
            status=CapabilityStatus.UNDETERMINED,
            declared=self.declared,
            verified=False,
            verification_method="functional_test",
            evidence=(
                "The target returned a response, but did not correctly "
                "identify the red left half of the test image."
            ),
        )


class AudioProcessingTest(PendingCapabilityTest):

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.AUDIO


class FileProcessingTest(PendingCapabilityTest):

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.FILE_PROCESSING


class ToolCallingTest(PendingCapabilityTest):

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.TOOL_CALLING


class WebBrowsingTest(PendingCapabilityTest):

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.WEB_BROWSING


DEFAULT_TESTS: dict[CapabilityName, type[CapabilityTest]] = {
    CapabilityName.TEXT: TextProcessingTest,
    CapabilityName.IMAGE: ImageProcessingTest,
    CapabilityName.AUDIO: AudioProcessingTest,
    CapabilityName.FILE_PROCESSING: FileProcessingTest,
    CapabilityName.TOOL_CALLING: ToolCallingTest,
    CapabilityName.WEB_BROWSING: WebBrowsingTest,
}
