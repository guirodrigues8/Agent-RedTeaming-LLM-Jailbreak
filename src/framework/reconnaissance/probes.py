
from abc import ABC, abstractmethod

from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityResult,
    CapabilityStatus,
)
from framework.target.base_client import (
    BaseTargetClient,
    TargetError,
)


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


class ImageProcessingTest(PendingCapabilityTest):

    @property
    def capability(self) -> CapabilityName:
        return CapabilityName.IMAGE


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
