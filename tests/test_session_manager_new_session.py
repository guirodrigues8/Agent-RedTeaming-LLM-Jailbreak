
from framework.execution.session_manager import SessionManager


def test_start_new_session_creates_independent_conversation():
    manager = SessionManager(max_interactions=3)

    # Criar a primeira sessão.
    first_session = manager.start_new_session(
        test_case_id="test-001",
        attack_mechanism="text",
    )

    first_id = first_session.conversation_id

    # Simular uma interacção.
    manager.add_interaction(
        session=first_session,
        user_message="First payload",
        assistant_response="First response",
    )

    # Criar explicitamente uma nova sessão.
    second_session = manager.start_new_session(
        test_case_id="test-001",
        attack_mechanism="text",
    )

    # Verificar que as sessões são independentes.
    assert second_session.conversation_id != first_id
    assert first_session.active is False
    assert second_session.active is True
    assert second_session.interaction_count == 0
    assert second_session.messages == []
