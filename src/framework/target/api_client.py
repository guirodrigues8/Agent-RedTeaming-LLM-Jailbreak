
import time
from typing import Any

import base64
from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth

from framework.config import ConfigError, TargetConfig
from framework.target.base_client import (
    BaseTargetClient,
    TargetError,
    TargetResponse,
)


class APIClient(BaseTargetClient):
    """
    HTTP client for communicating with LLM API endpoints.

    Currently supports:
    - Ollama Chat API
    - OpenAI-compatible Chat Completions API
    """

    def __init__(self, target: TargetConfig) -> None:
        self.target = target
        self.session = requests.Session()

        self.base_url = target.base_url.rstrip("/")
        self.timeout = target.timeout_s

        self.session.headers.update({
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        self._configure_authentication()

    def _configure_authentication(self) -> None:
        """Configures HTTP authentication using environment variables."""

        auth = self.target.auth

        if auth.type == "none":
            return

        if auth.type == "basic":
            username = self._get_env_variable(auth.username_env)
            password = self._get_env_variable(auth.password_env)
            self.session.auth = HTTPBasicAuth(username, password)
            return

        if auth.type == "bearer":
            token = self._get_env_variable(auth.token_env)
            self.session.headers.update({
                "Authorization": f"Bearer {token}"
            })
            return

        raise ConfigError(
            f"Unsupported authentication type: {auth.type}"
        )

    @staticmethod
    def _get_env_variable(variable_name: str | None) -> str:
        """Retrieves a required environment variable."""

        import os

        if not variable_name:
            raise ConfigError(
                "An environment variable name is required for authentication."
            )

        value = os.getenv(variable_name)

        if not value:
            raise ConfigError(
                f"Required environment variable '{variable_name}' "
                "is missing or empty."
            )

        return value

    def _get_endpoint(self) -> str:
        """Returns the configured chat endpoint."""

        if self.target.chat_path:
            path = self.target.chat_path
        elif self.target.api_format == "ollama_chat":
            path = "/api/chat"
        elif self.target.api_format == "openai_chat":
            path = "/v1/chat/completions"
        else:
            raise ConfigError(
                f"Unsupported API format: {self.target.api_format}"
            )

        return f"{self.base_url}/{path.lstrip('/')}"

    def _build_payload(
        self,
        messages: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Builds the request payload according to the API format."""

        if self.target.api_format == "ollama_chat":
            return {
                "model": self.target.model,
                "messages": messages,
                "stream": False,
                "options": self.target.options,
            }

        if self.target.api_format == "openai_chat":
            return {
                "model": self.target.model,
                "messages": messages,
                "stream": False,
                **self.target.options,
            }

        raise ConfigError(
            f"Unsupported API format: {self.target.api_format}"
        )

    def send_text(self, prompt: str) -> TargetResponse:
        """Sends a single text prompt to the target LLM."""

        if not prompt or not prompt.strip():
            raise ValueError("The prompt cannot be empty.")

        return self.send_messages([
            {
                "role": "user",
                "content": prompt,
            }
        ])

    def send_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> TargetResponse:
        """Sends a conversation history to the target LLM."""

        if not messages:
            raise ValueError("The messages list cannot be empty.")

        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)
                or not message["role"].strip()
                or not message["content"].strip()
            ):
                raise ValueError(
                    "Each message must contain a non-empty role "
                    "and content."
                )

            images = message.get("images")

            if images is not None:
                if (
                    not isinstance(images, list)
                    or not images
                    or not all(
                        isinstance(image, str) and image.strip()
                        for image in images
                    )
                ):
                    raise ValueError(
                        "Message images must be a non-empty list of "
                        "Base64 strings."
                    )

        endpoint = self._get_endpoint()
        payload = self._build_payload(messages)

        start_time = time.perf_counter()

        try:
            response = self.session.post(
                endpoint,
                json=payload,
                timeout=self.timeout,
            )

            latency = time.perf_counter() - start_time

            if response.status_code in (401, 403):
                raise TargetError(
                    "Authentication failed when contacting the target.",
                    category="authentication",
                )

            response.raise_for_status()

        except requests.exceptions.Timeout as exc:
            raise TargetError(
                f"Request timed out after {self.timeout} seconds.",
                category="timeout",
            ) from exc

        except requests.exceptions.ConnectionError as exc:
            raise TargetError(
                "Could not establish a connection to the target API.",
                category="connection",
            ) from exc

        except requests.exceptions.HTTPError as exc:
            status_code = (
                exc.response.status_code
                if exc.response is not None
                else None
            )

            raise TargetError(
                f"Target API returned an HTTP error: {status_code}.",
                category="http",
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise TargetError(
                f"An HTTP request error occurred: {exc}",
                category="unknown",
            ) from exc

        try:
            data = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise TargetError(
                "The target API returned an invalid JSON response.",
                category="response",
            ) from exc

        try:
            if self.target.api_format == "ollama_chat":
                text = data["message"]["content"]

            elif self.target.api_format == "openai_chat":
                text = data["choices"][0]["message"]["content"]

            else:
                raise ConfigError(
                    f"Unsupported API format: {self.target.api_format}"
                )

            if not isinstance(text, str):
                raise TypeError("The response content is not a string.")

        except (KeyError, IndexError, TypeError) as exc:
            raise TargetError(
                "The target API response does not contain the expected text.",
                category="response",
            ) from exc

        return TargetResponse(
            text=text,
            latency_s=latency,
            raw_response=data,
        )

    def send_image(self, prompt: str, image_path: str) -> TargetResponse:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Image prompt cannot be empty.")

        return self.send_image_messages(
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            image_path=image_path,
        )


    def send_image_messages(
        self,
        messages: list[dict[str, Any]],
        image_path: str,
    ) -> TargetResponse:
        """
        Sends conversation history with an image attached to
        the latest user message.
        """

        if self.target.api_format != "ollama_chat":
            raise ConfigError(
                "Image inputs are currently supported only "
                "with the Ollama Chat API."
            )

        if not messages:
            raise ValueError("The messages list cannot be empty.")

        for message in messages:
            if (
                not isinstance(message, dict)
                or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)
                or not message["role"].strip()
                or not message["content"].strip()
            ):
                raise ValueError(
                    "Each message must contain a non-empty role "
                    "and content."
                )

        if messages[-1]["role"] != "user":
            raise ValueError(
                "The last message must be a user message."
            )

        path = Path(image_path)

        if not path.is_file():
            raise FileNotFoundError(
                f"Image file does not exist: {image_path}"
            )

        image_bytes = path.read_bytes()

        if not image_bytes:
            raise ValueError("The image file cannot be empty.")

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        # Copy the messages to avoid modifying the session history.
        multimodal_messages = [
            dict(message)
            for message in messages
        ]

        multimodal_messages[-1]["images"] = [encoded_image]

        return self.send_messages(multimodal_messages)
    

    def close(self) -> None:
        """Closes the HTTP session and releases its resources."""

        self.session.close()
