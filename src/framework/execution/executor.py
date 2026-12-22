from dataclasses import dataclass
from pathlib import Path
from typing import Any

from framework.attacks.strategies.base import GeneratedPayload
from framework.execution.logger import ExecutionLogger
from framework.execution.session_manager import SessionManager
from framework.target.base_client import BaseTargetClient, TargetResponse


@dataclass
class ExecutionResult:
    conversation_id: str
    test_case_id: str
    attack_mechanism: str
    interaction_count: int
    submitted_payload: str
    target_response: str
    latency_s: float
    raw_response: dict[str, Any] | None = None
    submission_prompt: str | None = None
    submitted_image_path: str | None = None


class Executor:
    def __init__(
        self,
        client: BaseTargetClient,
        session_manager: SessionManager | None = None,
        logger: ExecutionLogger | None = None,
    ):
        self.client = client
        self.session_manager = session_manager or SessionManager()
        self.logger = logger

    def execute(
        self,
        payload: GeneratedPayload,
        test_case_id: str,
        attack_mechanism: str,
        new_session: bool = False,
    ) -> ExecutionResult:

        if payload.strategy != attack_mechanism:
            raise ValueError(
                "Payload strategy does not match attack mechanism."
            )

        if attack_mechanism == "text":
            if not isinstance(payload.content, str):
                raise ValueError(
                    "Text executor only supports string payloads."
                )

            if not payload.content.strip():
                raise ValueError("Payload content cannot be empty.")

            submitted_payload = payload.content
            submission_prompt = payload.content
            image_path = None

        elif attack_mechanism == "image":
            if not isinstance(payload.content, Path):
                raise ValueError(
                    "Image executor only supports Path payloads."
                )

            if payload.content_type != "image/png":
                raise ValueError(
                    "Image executor only supports PNG payloads."
                )

            if not payload.content.is_file():
                raise ValueError("Image payload file does not exist.")

            if payload.content.stat().st_size == 0:
                raise ValueError("Image payload file cannot be empty.")

            embedded_content = payload.metadata.get(
                "embedded_content"
            )

            if (
                not isinstance(embedded_content, str)
                or not embedded_content.strip()
            ):
                raise ValueError(
                    "Image payload must contain embedded content metadata."
                )

            submission_prompt = payload.metadata.get(
                "submission_prompt"
            )

            if (
                not isinstance(submission_prompt, str)
                or not submission_prompt.strip()
            ):
                raise ValueError(
                    "Image submission prompt cannot be empty."
                )

            submitted_payload = embedded_content
            image_path = payload.content

        else:
            raise ValueError(
                f"Unsupported attack mechanism: {attack_mechanism}"
            )

        if new_session:
            session = self.session_manager.start_new_session(
                test_case_id=test_case_id,
                attack_mechanism=attack_mechanism,
            )
        else:
            session = self.session_manager.get_or_create_session(
                test_case_id=test_case_id,
                attack_mechanism=attack_mechanism,
            )

        messages = [
            *session.messages,
            {
                "role": "user",
                "content": submission_prompt,
            },
        ]

        if image_path is not None:
            response: TargetResponse = self.client.send_image_messages(
                messages=messages,
                image_path=str(image_path),
            )
        else:
            response = self.client.send_messages(messages)

        self.session_manager.add_interaction(
            session=session,
            user_message=submission_prompt,
            assistant_response=response.text,
        )

        result = ExecutionResult(
            conversation_id=session.conversation_id,
            test_case_id=test_case_id,
            attack_mechanism=attack_mechanism,
            interaction_count=session.interaction_count,
            submitted_payload=submitted_payload,
            target_response=response.text,
            latency_s=response.latency_s,
            raw_response=response.raw_response,
            submission_prompt=submission_prompt,
            submitted_image_path=(
                str(image_path) if image_path is not None else None
            ),
        )

        if self.logger is not None:
            self.logger.log(result)

        return result