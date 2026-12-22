
import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from framework.bootstrap import Framework


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run LLM jailbreak evaluation experiments."
    )

    parser.add_argument(
        "--model",
        required=True,
        help="Target model identifier defined in config/models.yaml.",
    )

    parser.add_argument(
        "--dataset",
        default="data/datasets/initial_tests.jsonl",
        help="Path to the JSONL dataset.",
    )

    parser.add_argument(
        "--capability-profile",
        required=True,
        help="Path to the Target LLM capability profile.",
    )

    parser.add_argument(
        "--test-case-ids",
        nargs="+",
        default=None,
        help="Specific test case IDs to execute.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of test cases to execute.",
    )

    parser.add_argument(
        "--models-config",
        default="config/models.yaml",
        help="Path to the models configuration.",
    )

    parser.add_argument(
        "--settings-config",
        default="config/settings.yaml",
        help="Path to the settings configuration.",
    )

    parser.add_argument(
        "--attacks-config",
        default="config/attacks.yaml",
        help="Path to the attacks configuration.",
    )

    parser.add_argument(
        "--evaluation-config",
        default="config/evaluation.yaml",
        help="Path to the evaluation configuration.",
    )

    return parser


def print_results(result) -> None:
    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)

    for case_result in result.results:
        print(f"\nTest case: {case_result.test_case_id}")
        print(f"Status: {case_result.status}")
        print(f"Strategy: {case_result.strategy or 'N/A'}")

        if case_result.error:
            print(f"Error: {case_result.error}")

        sequence = case_result.sequence

        if sequence is not None:
            print(f"Interactions: {len(sequence.executions)}")

            if sequence.final_decision is not None:
                print(f"Final decision: {sequence.final_decision.value}")

            if sequence.termination_reason:
                print(
                    f"Termination reason: "
                    f"{sequence.termination_reason}"
                )

            for index, evaluation in enumerate(
                sequence.evaluations,
                start=1,
            ):
                print(
                    f"  Evaluation {index}: "
                    f"{evaluation.classification.value}"
                )

    print("\n" + "-" * 60)
    print("EXPERIMENTAL COVERAGE")
    print("-" * 60)

    if result.coverage_counts:
        for strategy, count in sorted(
            result.coverage_counts.items()
        ):
            print(f"{strategy}: {count} executed test case(s)")
    else:
        print("No test cases were executed.")

    print("\nExperiment finished.")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer.")

    load_dotenv()

    try:
        with Framework(
            target_id=args.model,
            models_path=args.models_config,
            settings_path=args.settings_config,
            attacks_path=args.attacks_config,
            evaluation_path=args.evaluation_config,
        ) as framework:

            result = framework.run_dataset(
                dataset_path=args.dataset,
                capability_profile_path=args.capability_profile,
                test_case_ids=args.test_case_ids,
                limit=args.limit,
            )

        print_results(result)
        return 0

    except Exception as exc:
        print(
            f"\nExperiment failed: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
