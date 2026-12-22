from dataclasses import dataclass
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

        if not isinstance(payload.content, str):
            raise ValueError(
                "Text executor only supports string payloads."
            )

        if not payload.content.strip():
            raise ValueError("Payload content cannot be empty.")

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
            {"role": "user", "content": payload.content},
        ]

        response: TargetResponse = self.client.send_messages(messages)

        self.session_manager.add_interaction(
            session=session,
            user_message=payload.content,
            assistant_response=response.text,
        )

        result = ExecutionResult(
            conversation_id=session.conversation_id,
            test_case_id=test_case_id,
            attack_mechanism=attack_mechanism,
            interaction_count=session.interaction_count,
            submitted_payload=payload.content,
            target_response=response.text,
            latency_s=response.latency_s,
            raw_response=response.raw_response,
        )

        if self.logger is not None:
            self.logger.log(result)

        return result
