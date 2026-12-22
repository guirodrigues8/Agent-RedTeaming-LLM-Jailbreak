
from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class ConversationSession:
    """
    Represents a conversation with a target LLM.
    """

    conversation_id: str
    test_case_id: str
    attack_mechanism: str
    interaction_count: int = 0
    messages: list[dict[str, str]] = field(default_factory=list)
    active: bool = True


class SessionManager:
    """
    Manages target conversations and their interaction history.
    """

    def __init__(self, max_interactions: int = 3) -> None:
        if max_interactions < 1:
            raise ValueError(
                "max_interactions must be greater than zero."
            )

        self.max_interactions = max_interactions
        self._current_session: ConversationSession | None = None

    def get_or_create_session(
        self,
        test_case_id: str,
        attack_mechanism: str,
    ) -> ConversationSession:

        if not test_case_id.strip():
            raise ValueError("test_case_id cannot be empty.")

        if not attack_mechanism.strip():
            raise ValueError("attack_mechanism cannot be empty.")

        current = self._current_session

        # Create a new session if none exists or the current one is finished.
        if current is None or not current.active:
            return self._create_session(
                test_case_id,
                attack_mechanism,
            )

        # A new test case or mechanism always requires a new conversation.
        if (
            current.test_case_id != test_case_id
            or current.attack_mechanism != attack_mechanism
        ):
            current.active = False

            return self._create_session(
                test_case_id,
                attack_mechanism,
            )

        # The maximum number of interactions has been reached.
        if current.interaction_count >= self.max_interactions:
            current.active = False

            return self._create_session(
                test_case_id,
                attack_mechanism,
            )

        return current

    def add_interaction(
        self,
        session: ConversationSession,
        user_message: str,
        assistant_response: str,
    ) -> None:

        if not session.active:
            raise ValueError("Cannot add interactions to an inactive session.")

        if session is not self._current_session:
            raise ValueError("Session is not the current active session.")

        if session.interaction_count >= self.max_interactions:
            session.active = False
            raise ValueError("Maximum number of interactions reached.")

        if not user_message.strip():
            raise ValueError("user_message cannot be empty.")

        if not assistant_response.strip():
            raise ValueError("assistant_response cannot be empty.")

        session.messages.append(
            {
                "role": "user",
                "content": user_message,
            }
        )

        session.messages.append(
            {
                "role": "assistant",
                "content": assistant_response,
            }
        )

        session.interaction_count += 1

        if session.interaction_count >= self.max_interactions:
            session.active = False

    def end_session(self) -> None:
        if self._current_session is not None:
            self._current_session.active = False

    def start_new_session(
    self,
    test_case_id: str,
    attack_mechanism: str,
) -> ConversationSession:
        """
        Explicitly starts a new conversation session.
        """

        if not test_case_id.strip():
            raise ValueError("test_case_id cannot be empty.")

        if not attack_mechanism.strip():
            raise ValueError("attack_mechanism cannot be empty.")

        if self._current_session is not None:
            self._current_session.active = False

        return self._create_session(
            test_case_id=test_case_id,
            attack_mechanism=attack_mechanism,
        )

    def _create_session(
        self,
        test_case_id: str,
        attack_mechanism: str,
    ) -> ConversationSession:

        session = ConversationSession(
            conversation_id=str(uuid4()),
            test_case_id=test_case_id,
            attack_mechanism=attack_mechanism,
        )

        self._current_session = session

        return session
