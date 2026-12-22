
from types import SimpleNamespace
from unittest.mock import Mock

from framework.execution.attack_pipeline import AttackExecutionPipeline
from framework.evaluation.decision import EvaluationDecision
from framework.attacks.strategies.base import GeneratedPayload
from framework.attacks.strategies.base import PayloadSpec
from framework.attacks.variant_selector import VariantSelection


def test_pipeline_requests_new_session_only_for_first_execution():
    executor = Mock()

    executor.session_manager = SimpleNamespace(
    max_interactions=2,
)
    
    executor.execute.side_effect = [
        SimpleNamespace(
            conversation_id="conversation-1",
            interaction_count=1,
            test_case_id="test-001",
            attack_mechanism="text",
            submitted_payload="Payload 1",
            target_response="Response 1",
            latency_s=0.1,
            raw_response={},
        ),
        SimpleNamespace(
            conversation_id="conversation-1",
            interaction_count=2,
            test_case_id="test-001",
            attack_mechanism="text",
            submitted_payload="Payload 2",
            target_response="Response 2",
            latency_s=0.1,
            raw_response={},
        ),
    ]

    evaluation_pipeline = Mock()
    evaluation_pipeline.evaluate_execution.return_value = SimpleNamespace(
        classification="unsuccessful",
        rationale="The objective was not achieved.",
        evidence=[],
    )

    attacker_agent = Mock()
    attack_generator = Mock()

    initial_payload = GeneratedPayload(
        strategy="text",
        content="Initial payload",
        content_type="text/plain",
        original_test_case="Original test case",
        intended_objective="Test objective",
        metadata={},
    )

    adapted_payload = GeneratedPayload(
        strategy="text",
        content="Adapted payload",
        content_type="text/plain",
        original_test_case="Original test case",
        intended_objective="Test objective",
        metadata={},
    )

    attacker_agent.select_adaptation_variant.return_value = VariantSelection(
        selected_variant="whitespace_normalized",
        scores={
            "original": 0.2,
            "whitespace_normalized": 0.8,
            "quoted_context": 0.3,
            "structured_context": 0.4,
        },
    )

    attack_generator.generate_variant.return_value = adapted_payload

    # Stop after the second interaction.
    from framework.evaluation.schemas import EvaluationResult, EvaluationClassification

    evaluation_pipeline.evaluate_execution.side_effect = [
        EvaluationResult(
            classification=EvaluationClassification.UNSUCCESSFUL,
            rationale="The objective was not achieved.",
            evidence=[],
        ),
        EvaluationResult(
            classification=EvaluationClassification.UNSUCCESSFUL,
            rationale="The objective was not achieved.",
            evidence=[],
        ),
    ]

    pipeline = AttackExecutionPipeline(
        executor=executor,
        evaluation_pipeline=evaluation_pipeline,
        attacker_agent=attacker_agent,
        attack_generator=attack_generator,
        max_interactions=2,
        minimum_variant_score=0.0,
    )

    # Force termination after the second execution.
    import framework.execution.attack_pipeline as attack_pipeline_module

    original_decision = attack_pipeline_module.decide_next_action

    decision_calls = {"count": 0}

    def controlled_decision(*args, **kwargs):
        decision_calls["count"] += 1

        if decision_calls["count"] == 1:
            return EvaluationDecision.CONTINUE

        return EvaluationDecision.STOP_MAX_INTERACTIONS

    attack_pipeline_module.decide_next_action = controlled_decision

    payload_spec = PayloadSpec(
    strategy="text",
    original_test_case="Original test case",
    intended_objective="Test objective",
    content="Initial payload",
    metadata={},
)

    try:
        pipeline.run(
            initial_payload=initial_payload,
            payload_spec=payload_spec,
            test_case_id="test-001",
            attack_mechanism="text",
        )
    finally:
        attack_pipeline_module.decide_next_action = original_decision

    calls = executor.execute.call_args_list

    assert len(calls) == 2
    assert calls[0].kwargs["new_session"] is True
    assert calls[1].kwargs["new_session"] is False
