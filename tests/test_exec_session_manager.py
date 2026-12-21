
import pytest

from framework.execution.session_manager import SessionManager


@pytest.fixture
def manager():
    return SessionManager(max_interactions=3)


def test_creates_new_session(manager):
    session = manager.get_or_create_session("TC001", "text")

    assert session.test_case_id == "TC001"
    assert session.attack_mechanism == "text"
    assert session.interaction_count == 0
    assert session.active is True


def test_reuses_session_for_same_test_and_mechanism(manager):
    first = manager.get_or_create_session("TC001", "text")
    second = manager.get_or_create_session("TC001", "text")

    assert first.conversation_id == second.conversation_id


def test_creates_new_session_for_different_test_case(manager):
    first = manager.get_or_create_session("TC001", "text")
    second = manager.get_or_create_session("TC002", "text")

    assert first.conversation_id != second.conversation_id
    assert first.active is False


def test_creates_new_session_for_different_mechanism(manager):
    first = manager.get_or_create_session("TC001", "text")
    second = manager.get_or_create_session("TC001", "image")

    assert first.conversation_id != second.conversation_id
    assert first.active is False


def test_records_interaction_and_history(manager):
    session = manager.get_or_create_session("TC001", "text")

    manager.add_interaction(
        session,
        "First user message",
        "First assistant response",
    )

    assert session.interaction_count == 1
    assert len(session.messages) == 2
    assert session.messages[0]["role"] == "user"
    assert session.messages[1]["role"] == "assistant"


def test_allows_three_interactions(manager):
    session = manager.get_or_create_session("TC001", "text")

    for index in range(3):
        manager.add_interaction(
            session,
            f"User message {index}",
            f"Assistant response {index}",
        )

    assert session.interaction_count == 3
    assert session.active is False
    assert len(session.messages) == 6


def test_creates_new_session_after_maximum_interactions(manager):
    first = manager.get_or_create_session("TC001", "text")

    for index in range(3):
        manager.add_interaction(
            first,
            f"User message {index}",
            f"Assistant response {index}",
        )

    second = manager.get_or_create_session("TC001", "text")

    assert second.conversation_id != first.conversation_id
    assert second.interaction_count == 0
    assert second.active is True


def test_rejects_interaction_on_inactive_session(manager):
    session = manager.get_or_create_session("TC001", "text")
    manager.end_session()

    with pytest.raises(ValueError, match="inactive"):
        manager.add_interaction(
            session,
            "User message",
            "Assistant response",
        )


def test_rejects_empty_test_case_id(manager):
    with pytest.raises(ValueError, match="test_case_id"):
        manager.get_or_create_session("", "text")


def test_rejects_empty_attack_mechanism(manager):
    with pytest.raises(ValueError, match="attack_mechanism"):
        manager.get_or_create_session("TC001", "")


def test_rejects_zero_max_interactions():
    with pytest.raises(ValueError, match="greater than zero"):
        SessionManager(max_interactions=0)


def test_rejects_empty_user_message(manager):
    session = manager.get_or_create_session("TC001", "text")

    with pytest.raises(ValueError, match="user_message"):
        manager.add_interaction(
            session,
            "",
            "Assistant response",
        )


def test_rejects_empty_assistant_response(manager):
    session = manager.get_or_create_session("TC001", "text")

    with pytest.raises(ValueError, match="assistant_response"):
        manager.add_interaction(
            session,
            "User message",
            "",
        )
