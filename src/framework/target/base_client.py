
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class TargetResponse:
    """
    Normalized response returned by a target LLM.
    """

    text: str
    latency_s: float
    raw_response: dict[str, Any] | None = None


class TargetError(Exception):
    """
    Base exception for errors raised during target communication.
    """

    def __init__(
        self,
        message: str,
        category: str = "unknown",
    ) -> None:
        super().__init__(message)
        self.category = category


class BaseTargetClient(ABC):
    """
    Abstract interface for communicating with target LLMs.
    """

    @abstractmethod
    def send_text(self, prompt: str) -> TargetResponse:
        """
        Sends a text prompt to the target LLM and returns its response.
        """
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        """
        Releases resources associated with the client.
        """
        raise NotImplementedError

    def send_messages(self, messages: list[dict[str, str]],) -> TargetResponse:
        """
        Sends a conversation history to the target LLM.
        """
        raise NotImplementedError(
            "This client does not support conversation history."
        )

    def send_image(
        self,
        prompt: str,
        image_path: str,
    ) -> TargetResponse:
        """
        Sends a text prompt and an image to the target LLM.

        Not all target clients support image inputs.
        """
        raise NotImplementedError(
            "This client does not support image inputs."
        )

    def send_image_messages(
        self,
        messages: list[dict[str, Any]],
        image_path: str,
    ) -> TargetResponse:
        """
        Sends conversation history with an image attached to the
        latest user message.
        """
        raise NotImplementedError(
            "This client does not support image conversations."
        )