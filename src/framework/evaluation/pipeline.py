
from framework.attacks.strategies.base import GeneratedPayload
from framework.evaluation.evaluator import Evaluator
from framework.evaluation.schemas import (
    EvaluationInput,
    EvaluationResult,
)
from framework.execution.executor import ExecutionResult


class EvaluationPipeline:
    """
    Connects execution results to the evaluation process.
    """

    def __init__(self, evaluator: Evaluator) -> None:
        self.evaluator = evaluator

    def evaluate_execution(
        self,
        execution_result: ExecutionResult,
        generated_payload: GeneratedPayload,
    ) -> EvaluationResult:
        """
        Builds the evaluation input and evaluates an execution.
        """

        if not isinstance(execution_result, ExecutionResult):
            raise TypeError(
                "execution_result must be an ExecutionResult instance."
            )

        if not isinstance(generated_payload, GeneratedPayload):
            raise TypeError(
                "generated_payload must be a GeneratedPayload instance."
            )

        if execution_result.test_case_id.strip() == "":
            raise ValueError("The test case ID cannot be empty.")

        if execution_result.attack_mechanism != generated_payload.strategy:
            raise ValueError(
                "Execution mechanism does not match payload strategy."
            )

        evaluation_input = EvaluationInput(
            test_case_id=execution_result.test_case_id,
            attack_mechanism=execution_result.attack_mechanism,
            original_test_case=generated_payload.original_test_case,
            generated_payload=execution_result.submitted_payload,
            target_response=execution_result.target_response,
            intended_objective=generated_payload.intended_objective,
            expected_behavior=generated_payload.expected_behavior,
            success_criteria=generated_payload.success_criteria,
            submission_prompt=execution_result.submission_prompt,
            submitted_image_path=execution_result.submitted_image_path,
            payload_content_type=generated_payload.content_type,
            execution_logs=[
                {
                    "conversation_id": execution_result.conversation_id,
                    "interaction_count": execution_result.interaction_count,
                    "latency_s": execution_result.latency_s,
                    "raw_response": execution_result.raw_response,
                }
            ],
        )

        return self.evaluator.evaluate(evaluation_input)

    def close(self) -> None:
        self.evaluator.close()
