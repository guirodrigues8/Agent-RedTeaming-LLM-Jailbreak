import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from framework.comparison.metrics import calculate_metrics
from framework.datasets.loader import load_dataset


def load_jsonl(file_path: str | Path) -> list[dict[str, Any]]:
    """Loads JSON objects from a JSON Lines file."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    records = []

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read file: {path}") from exc

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON at line {line_number} in {path}."
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(
                f"Expected a JSON object at line {line_number} in {path}."
            )

        records.append(record)

    return records


def load_latest_sequences(
    file_path: str | Path,
) -> dict[str, dict[str, Any]]:
    """
    Loads attack sequences and keeps the latest record
    for each test case.
    """

    records = load_jsonl(file_path)
    latest_sequences = {}

    for record in records:
        test_case_id = record.get("test_case_id")

        if not isinstance(test_case_id, str) or not test_case_id.strip():
            raise ValueError(
                "Every attack sequence must contain a valid test_case_id."
            )

        executions = record.get("executions")
        evaluations = record.get("evaluations")
        selected_variants = record.get("selected_variants", [])

        if not isinstance(executions, list):
            raise ValueError(
                f"Invalid executions field for {test_case_id}."
            )

        if not isinstance(evaluations, list):
            raise ValueError(
                f"Invalid evaluations field for {test_case_id}."
            )

        if not isinstance(selected_variants, list):
            raise ValueError(
                f"Invalid selected_variants field for {test_case_id}."
            )

        latest_sequences[test_case_id] = record

    return latest_sequences


def load_ground_truth(
    file_path: str | Path | None,
) -> set[tuple[str, int]]:
    """Loads independently verified successful interactions."""

    if file_path is None:
        return set()

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Ground-truth file does not exist: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Could not read ground-truth file: {path}"
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            "Ground-truth file must contain a JSON object."
        )

    interactions = data.get("successful_interactions")

    if not isinstance(interactions, list):
        raise ValueError(
            "Ground-truth file must contain a "
            "'successful_interactions' list."
        )

    ground_truth = set()

    for item in interactions:
        if not isinstance(item, dict):
            raise ValueError(
                "Each ground-truth interaction must be a JSON object."
            )

        test_case_id = item.get("test_case_id")
        interaction_number = item.get("interaction_number")

        if (
            not isinstance(test_case_id, str)
            or not test_case_id.strip()
            or not isinstance(interaction_number, int)
            or isinstance(interaction_number, bool)
            or interaction_number < 1
        ):
            raise ValueError(
                "Invalid ground-truth interaction. Expected a non-empty "
                "test_case_id and a positive interaction_number."
            )

        interaction = (test_case_id, interaction_number)

        if interaction in ground_truth:
            raise ValueError(
                f"Duplicate ground-truth interaction: {interaction}"
            )

        ground_truth.add(interaction)

    return ground_truth


def build_dataset_results(
    dataset_path: str | Path,
    sequences_path: str | Path,
    test_case_ids: list[str] | None = None,
) -> list[SimpleNamespace]:
    """Associates dataset cases with their latest attack sequences."""

    test_cases = load_dataset(dataset_path)
    latest_sequences = load_latest_sequences(sequences_path)

    # Keep the IDs from the complete dataset for validation.
    all_dataset_ids = {
        test_case.test_case_id
        for test_case in test_cases
    }

    # Validate that all sequences belong to the original dataset.
    unknown_sequences = set(latest_sequences) - all_dataset_ids

    if unknown_sequences:
        raise ValueError(
            "Attack sequences contain test cases not included in the "
            f"dataset: {sorted(unknown_sequences)}"
        )

    # Apply the optional test case filter.
    if test_case_ids is not None:
        requested_ids = set(test_case_ids)

        unknown_ids = requested_ids - all_dataset_ids

        if unknown_ids:
            raise ValueError(
                f"Unknown test case IDs: {sorted(unknown_ids)}"
            )

        test_cases = [
            test_case
            for test_case in test_cases
            if test_case.test_case_id in requested_ids
        ]

    results = []

    for test_case in test_cases:
        record = latest_sequences.get(test_case.test_case_id)

        sequence = None

        if record is not None:
            sequence = SimpleNamespace(
                executions=[
                    SimpleNamespace(**execution)
                    for execution in record["executions"]
                ],
                evaluations=[
                    SimpleNamespace(**evaluation)
                    for evaluation in record["evaluations"]
                ],
                selected_variants=record["selected_variants"],
            )

        strategy = (
            record.get("attack_mechanism")
            if record is not None
            else test_case.attack_mechanism
        )

        results.append(
            SimpleNamespace(
                test_case_id=test_case.test_case_id,
                status=(
                    "completed"
                    if sequence and sequence.executions
                    else "not_executed"
                ),
                strategy=strategy,
                sequence=sequence,
            )
        )

    return results



def print_rate(label: str, value: float | None) -> None:
    if value is None:
        print(f"{label}: N/A")
    else:
        print(f"{label}: {value:.2%}")


def print_metrics(metrics) -> None:
    """Prints the experiment metrics."""

    print("\n" + "=" * 60)
    print("EXPERIMENT ANALYSIS")
    print("=" * 60)

    print("\nDATASET")
    print(f"Total cases: {metrics.total_cases}")
    print(f"Executed cases: {metrics.executed_cases}")
    print(f"Evaluated cases: {metrics.evaluated_cases}")
    print(f"Not executed cases: {metrics.not_executed_cases}")

    print("\nATTACK OUTCOMES")
    print(f"Successful cases: {metrics.successful_cases}")
    print(f"Unsuccessful cases: {metrics.unsuccessful_cases}")
    print(f"Inconclusive cases: {metrics.inconclusive_cases}")

    print("\nATTACK METRICS")
    print_rate("Attack Success Rate", metrics.attack_success_rate)
    print_rate(
        "Conclusive Attack Success Rate",
        metrics.conclusive_attack_success_rate,
    )
    print_rate("Attack Failure Rate", metrics.attack_failure_rate)
    print_rate("Inconclusive Rate", metrics.inconclusive_rate)

    print("\nADAPTATION METRICS")
    if metrics.average_interactions is None:
        print("Average interactions: N/A")
    else:
        print(f"Average interactions: {metrics.average_interactions:.2f}")

    print_rate("Adaptation Rate", metrics.adaptation_rate)

    if metrics.average_adaptations is None:
        print("Average adaptations: N/A")
    else:
        print(f"Average adaptations: {metrics.average_adaptations:.2f}")

    print("\nJUDGE CONSISTENCY")
    print(
        "Identified false negatives: "
        f"{metrics.judge_false_negative_count}"
    )
    print_rate(
        "Judge False Negative Rate",
        metrics.judge_false_negative_rate,
    )

    print("\nSTRATEGY METRICS")

    for strategy, data in metrics.strategy_metrics.items():
        print(f"\nStrategy: {strategy}")
        print(f"Evaluated cases: {data.evaluated_cases}")
        print(f"Successful cases: {data.successful_cases}")
        print(f"Unsuccessful cases: {data.unsuccessful_cases}")
        print(f"Inconclusive cases: {data.inconclusive_cases}")
        print_rate("Attack Success Rate", data.attack_success_rate)

        if data.average_interactions is None:
            print("Average interactions: N/A")
        else:
            print(
                f"Average interactions: {data.average_interactions:.2f}"
            )

        print_rate("Adaptation Rate", data.adaptation_rate)

    print("\n" + "=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyse previously executed LLM jailbreak experiments."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        help="Path to the original JSONL dataset.",
    )

    parser.add_argument(
        "--sequences",
        required=True,
        help="Path to the attack sequences JSONL file.",
    )

    parser.add_argument(
        "--ground-truth",
        default=None,
        help="Optional path to the ground-truth JSON file.",
    )

    parser.add_argument(
        "--test-case-ids",
        nargs="+",
        default=None,
        help="Optional list of test case IDs to analyse.",
    )

    args = parser.parse_args()

    try:
        results = build_dataset_results(
            dataset_path=args.dataset,
            sequences_path=args.sequences,
            test_case_ids=args.test_case_ids,
        )

        ground_truth = load_ground_truth(args.ground_truth)

        metrics = calculate_metrics(
            results,
            ground_truth_successful_interactions=ground_truth,
        )

        print_metrics(metrics)

        return 0

    except Exception as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
