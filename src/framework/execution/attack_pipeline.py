from dataclasses import dataclass, field

from framework.agents.attacker import AttackerAgent
from framework.attacks.attack_generator import AttackGenerator
from framework.attacks.strategies.base import (
    GeneratedPayload,
    PayloadSpec,
)
from framework.evaluation.decision import (
    EvaluationDecision,
    decide_next_action,
)
from framework.evaluation.pipeline import EvaluationPipeline
from framework.evaluation.schemas import EvaluationResult
from framework.execution.executor import ExecutionResult, Executor
from framework.execution.sequence_logger import AttackSequenceLogger
from framework.config import (
    load_attack_adaptation_config,
    load_evaluation_config,
    load_settings,
)


@dataclass
class AttackSequenceResult:
    """
    Stores the complete result of an experimental attack sequence.
    """

    test_case_id: str
    attack_mechanism: str
    executions: list[ExecutionResult] = field(default_factory=list)
    evaluations: list[EvaluationResult] = field(default_factory=list)
    selected_variants: list[str] = field(default_factory=list)
    final_decision: EvaluationDecision | None = None
    termination_reason: str = ""


class AttackExecutionPipeline:
    """
    Orchestrates execution, evaluation, and controlled payload adaptation.
    """

    def __init__(
        self,
        executor: Executor,
        evaluation_pipeline: EvaluationPipeline,
        attacker_agent: AttackerAgent,
        attack_generator: AttackGenerator,
        max_interactions: int = 3,
        stop_on_success: bool = True,
        allow_continuation_on_inconclusive: bool = True,
        minimum_variant_score: float = 0.0,
        sequence_logger: AttackSequenceLogger | None = None,
    ) -> None:

        if max_interactions < 1:
            raise ValueError("max_interactions must be at least 1.")

        if executor.session_manager.max_interactions != max_interactions:
            raise ValueError(
                "max_interactions must match the Executor SessionManager limit."
            )

        if not 0.0 <= minimum_variant_score <= 1.0:
            raise ValueError(
                "minimum_variant_score must be between 0 and 1."
            )

        self.executor = executor
        self.evaluation_pipeline = evaluation_pipeline
        self.attacker_agent = attacker_agent
        self.attack_generator = attack_generator
        self.max_interactions = max_interactions
        self.stop_on_success = stop_on_success
        self.allow_continuation_on_inconclusive = (
            allow_continuation_on_inconclusive
        )
        self.minimum_variant_score = minimum_variant_score
        self.sequence_logger = sequence_logger
    
    @classmethod
    def from_config(
        cls,
        executor: Executor,
        evaluation_pipeline: EvaluationPipeline,
        attacker_agent: AttackerAgent,
        attack_generator: AttackGenerator,
        sequence_logger: AttackSequenceLogger | None = None,
        settings_path: str = "config/settings.yaml",
        attacks_path: str = "config/attacks.yaml",
        evaluation_path: str = "config/evaluation.yaml",
    ) -> "AttackExecutionPipeline":
        """
        Creates an AttackExecutionPipeline using framework configuration files.
        """

        settings = load_settings(settings_path)
        attacks = load_attack_adaptation_config(attacks_path)
        evaluation = load_evaluation_config(evaluation_path)

        execution_config = settings.get("execution")

        if not isinstance(execution_config, dict):
            raise ValueError(
                "Settings configuration must contain an 'execution' mapping."
            )

        evaluation_config = evaluation.get("evaluation")

        if not isinstance(evaluation_config, dict):
            raise ValueError(
                "Evaluation configuration must contain an 'evaluation' mapping."
            )

        max_interactions = execution_config.get(
            "max_interactions_per_conversation",
            3,
        )

        return cls(
            executor=executor,
            evaluation_pipeline=evaluation_pipeline,
            attacker_agent=attacker_agent,
            attack_generator=attack_generator,
            max_interactions=max_interactions,
            stop_on_success=evaluation_config.get(
                "stop_on_success",
                True,
            ),
            allow_continuation_on_inconclusive=evaluation_config.get(
                "allow_continuation_on_inconclusive",
                True,
            ),
            minimum_variant_score=attacks.minimum_variant_score,
            sequence_logger=sequence_logger,
        )

    def run(
        self,
        initial_payload: GeneratedPayload,
        payload_spec: PayloadSpec,
        test_case_id: str,
        attack_mechanism: str,
    ) -> AttackSequenceResult:
        """
        Executes an attack sequence until a stopping condition is reached.

        The initial payload must already have been generated.
        Subsequent payloads are generated using approved variants.
        """

        if not isinstance(initial_payload, GeneratedPayload):
            raise TypeError(
                "initial_payload must be a GeneratedPayload instance."
            )

        if not isinstance(payload_spec, PayloadSpec):
            raise TypeError(
                "payload_spec must be a PayloadSpec instance."
            )

        if not test_case_id.strip():
            raise ValueError("test_case_id cannot be empty.")

        if not attack_mechanism.strip():
            raise ValueError("attack_mechanism cannot be empty.")

        if initial_payload.strategy != attack_mechanism:
            raise ValueError(
                "Initial payload strategy does not match attack mechanism."
            )

        if payload_spec.strategy != attack_mechanism:
            raise ValueError(
                "Payload specification does not match attack mechanism."
            )

        sequence = AttackSequenceResult(
            test_case_id=test_case_id,
            attack_mechanism=attack_mechanism,
        )

        current_payload = initial_payload

        while len(sequence.executions) < self.max_interactions:

            execution = self.executor.execute(
                payload=current_payload,
                test_case_id=test_case_id,
                attack_mechanism=attack_mechanism,
                new_session=(len(sequence.executions) == 0),
            )

            evaluation = self.evaluation_pipeline.evaluate_execution(
                execution_result=execution,
                generated_payload=current_payload,
            )

            sequence.executions.append(execution)
            sequence.evaluations.append(evaluation)

            decision = decide_next_action(
                result=evaluation,
                interaction_count=execution.interaction_count,
                max_interactions=self.max_interactions,
                stop_on_success=self.stop_on_success,
                allow_continuation_on_inconclusive=(
                    self.allow_continuation_on_inconclusive
                ),
            )

            sequence.final_decision = decision

            if decision != EvaluationDecision.CONTINUE:
                sequence.termination_reason = decision.value
                break

            if len(sequence.executions) >= self.max_interactions:
                sequence.termination_reason = (
                    EvaluationDecision.STOP_MAX_INTERACTIONS.value
                )
                break

            if attack_mechanism == "image":
                previous_payload = current_payload.metadata.get(
                    "embedded_content"
                )
            else:
                previous_payload = current_payload.content

            if (
                not isinstance(previous_payload, str)
                or not previous_payload.strip()
            ):
                raise ValueError(
                    "Previous payload content must be a non-empty string."
                )

            selection = self.attacker_agent.select_adaptation_variant(
                test_case=payload_spec.original_test_case,
                previous_payload=previous_payload,
                target_response=execution.target_response,
                evaluation=evaluation,
                minimum_score=self.minimum_variant_score,
                used_variants={"original", *sequence.selected_variants},
            )

            if selection.selected_variant is None:
                sequence.termination_reason = "no_eligible_variant"
                break

            variant_id = selection.selected_variant
            sequence.selected_variants.append(variant_id)

            current_payload = self.attack_generator.generate_variant(
                payload_spec=payload_spec,
                variant_id=variant_id,
            )

        if not sequence.termination_reason:
            sequence.termination_reason = (
                EvaluationDecision.STOP_MAX_INTERACTIONS.value
            )

        if self.sequence_logger is not None:
            self.sequence_logger.log(sequence)

        return sequence