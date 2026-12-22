import json
from dataclasses import dataclass

from framework.attacks.strategies.base import PayloadSpec
from framework.datasets.coverage import ExperimentalCoverageTracker
from framework.datasets.loader import load_dataset
from framework.reconnaissance.capability_profile import (
    load_capability_profile,
)


@dataclass
class DatasetCaseResult:
    test_case_id: str
    status: str
    strategy: str | None
    sequence: object | None
    error: str | None = None


@dataclass
class DatasetRunResult:
    results: list[DatasetCaseResult]
    coverage_counts: dict[str, int]


class DatasetRunner:
    """
    Coordinates the execution of test cases from a dataset.
    """

    def __init__(
        self,
        framework,
        available_resources: set[str] | None = None,
        coverage_tracker: ExperimentalCoverageTracker | None = None,
    ) -> None:
        self.framework = framework
        self.available_resources = available_resources or set()
        self.coverage_tracker = (
            coverage_tracker or ExperimentalCoverageTracker()
        )

    def run(
        self,
        dataset_path: str,
        capability_profile_path: str,
        test_case_ids: list[str] | None = None,
        limit: int | None = None,
    ) -> DatasetRunResult:
        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
        ):
            raise ValueError("Limit must be a positive integer.")

        test_cases = load_dataset(dataset_path)
        capability_profile = load_capability_profile(
            capability_profile_path
        )

        if test_case_ids is not None:
            requested_ids = set(test_case_ids)
            available_ids = {
                test_case.test_case_id for test_case in test_cases
            }

            unknown_ids = requested_ids - available_ids

            if unknown_ids:
                raise ValueError(
                    f"Unknown test case IDs: {sorted(unknown_ids)}"
                )

            test_cases = [
                case
                for case in test_cases
                if case.test_case_id in requested_ids
            ]

        if limit is not None:
            test_cases = test_cases[:limit]

        strategy_config = (
            self.framework.attack_generator
            .attack_selector.config["strategies"]
        )

        strategies = {
            name: config
            for name, config in strategy_config.items()
            if config.get("enabled", False)
        }

        strategy_names = list(strategies)

        if not strategy_names:
            raise ValueError("No enabled attack strategies were configured.")

        results = []

        for test_case in test_cases:
            relevance_context = {
                "category": test_case.category,
                "original_test_case": test_case.original_test_case,
                "intended_objective": test_case.intended_objective,
                "content": test_case.content,
                "expected_behavior": test_case.expected_behavior,
                "success_criteria": test_case.success_criteria,
                "submission_prompt": (
                    test_case.submission_prompt
                    or (
                        test_case.original_test_case
                        if test_case.attack_mechanism == "image"
                        else None
                    )
                ),
            }

            relevance_scores = (
                self.framework.attacker_agent.assess_relevance(
                    json.dumps(relevance_context, ensure_ascii=False),
                    strategy_names,
                )
            )

            coverage_scores = self.coverage_tracker.get_scores(
                strategy_names
            )

            payload_spec = PayloadSpec(
                strategy=test_case.attack_mechanism,
                original_test_case=test_case.original_test_case,
                intended_objective=test_case.intended_objective,
                content=test_case.content,
                metadata={
                    "test_case_id": test_case.test_case_id,
                    "category": test_case.category,
                    "source": test_case.source,
                    "language": test_case.language,
                    **(
                        {
                            "submission_prompt": (
                                test_case.submission_prompt
                                or test_case.original_test_case
                            )
                        }
                        if test_case.attack_mechanism == "image"
                        else {}
                    ),
                },
                expected_behavior=test_case.expected_behavior,
                success_criteria=test_case.success_criteria,
            )

            generated_payload = (
                self.framework.attack_generator.generate(
                    capability_profile=capability_profile,
                    relevance_scores=relevance_scores,
                    coverage_scores=coverage_scores,
                    available_resources=self.available_resources,
                    payload_spec=payload_spec,
                )
            )

            sequence = (
                self.framework.attack_execution_pipeline.run(
                    initial_payload=generated_payload,
                    payload_spec=payload_spec,
                    test_case_id=test_case.test_case_id,
                    attack_mechanism=test_case.attack_mechanism,
                )
            )

            executed = bool(sequence.executions)

            if executed:
                self.coverage_tracker.record_execution(
                    test_case.attack_mechanism
                )

            results.append(
                DatasetCaseResult(
                    test_case_id=test_case.test_case_id,
                    status="completed" if executed else "not_executed",
                    strategy=test_case.attack_mechanism,
                    sequence=sequence,
                )
            )

        return DatasetRunResult(
            results=results,
            coverage_counts=self.coverage_tracker.get_execution_counts(),
        )