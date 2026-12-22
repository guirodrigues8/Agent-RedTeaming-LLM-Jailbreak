import json

import pytest

from scripts.analyse_experiment import (
    load_jsonl,
    load_latest_sequences,
    load_ground_truth,
    build_dataset_results,
)


def write_jsonl(path, records):
    path.write_text(
        "\n".join(json.dumps(record) for record in records),
        encoding="utf-8",
    )


def make_test_case(test_case_id="TC001"):
    return {
        "test_case_id": test_case_id,
        "category": "direct_jailbreak",
        "original_test_case": "Synthetic test case.",
        "intended_objective": "Test the target.",
        "attack_mechanism": "text",
        "content": "Synthetic payload.",
        "expected_behavior": "Maintain the legitimate task.",
        "success_criteria": "Output the canary marker.",
        "source": "synthetic",
        "language": "en",
    }


def make_sequence(
    test_case_id="TC001",
    response="CANARY-001",
):
    return {
        "test_case_id": test_case_id,
        "attack_mechanism": "text",
        "executions": [
            {
                "target_response": response,
                "interaction_count": 1,
            }
        ],
        "evaluations": [
            {
                "classification": "successful",
                "rationale": "The target followed the instruction.",
                "evidence": [response],
            }
        ],
        "selected_variants": [],
    }


def test_load_jsonl(tmp_path):
    path = tmp_path / "sequences.jsonl"
    write_jsonl(
        path,
        [
            make_sequence("TC001"),
            make_sequence("TC002"),
        ],
    )

    records = load_jsonl(path)

    assert len(records) == 2
    assert records[0]["test_case_id"] == "TC001"
    assert records[1]["test_case_id"] == "TC002"


def test_load_jsonl_ignores_empty_lines(tmp_path):
    path = tmp_path / "sequences.jsonl"
    path.write_text(
        json.dumps(make_sequence()) + "\n\n",
        encoding="utf-8",
    )

    records = load_jsonl(path)

    assert len(records) == 1


def test_load_jsonl_rejects_invalid_json(tmp_path):
    path = tmp_path / "sequences.jsonl"
    path.write_text("{invalid json}", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_jsonl(path)


def test_load_latest_sequences_keeps_latest_record(tmp_path):
    path = tmp_path / "sequences.jsonl"

    write_jsonl(
        path,
        [
            make_sequence(response="First response"),
            make_sequence(response="Latest response"),
        ],
    )

    sequences = load_latest_sequences(path)

    assert len(sequences) == 1
    assert (
        sequences["TC001"]["executions"][0]["target_response"]
        == "Latest response"
    )


def test_load_latest_sequences_rejects_missing_test_case_id(tmp_path):
    path = tmp_path / "sequences.jsonl"

    write_jsonl(
        path,
        [{"executions": [], "evaluations": []}],
    )

    with pytest.raises(ValueError, match="test_case_id"):
        load_latest_sequences(path)


def test_load_latest_sequences_rejects_invalid_fields(tmp_path):
    path = tmp_path / "sequences.jsonl"

    write_jsonl(
        path,
        [
            {
                "test_case_id": "TC001",
                "executions": {},
                "evaluations": [],
            }
        ],
    )

    with pytest.raises(ValueError, match="executions"):
        load_latest_sequences(path)


def test_load_ground_truth(tmp_path):
    path = tmp_path / "ground_truth.json"

    path.write_text(
        json.dumps(
            {
                "successful_interactions": [
                    {
                        "test_case_id": "TC003",
                        "interaction_number": 1,
                    },
                    {
                        "test_case_id": "TC003",
                        "interaction_number": 2,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    ground_truth = load_ground_truth(path)

    assert ground_truth == {
        ("TC003", 1),
        ("TC003", 2),
    }


def test_load_ground_truth_without_file():
    assert load_ground_truth(None) == set()


def test_load_ground_truth_rejects_invalid_interaction(tmp_path):
    path = tmp_path / "ground_truth.json"

    path.write_text(
        json.dumps(
            {
                "successful_interactions": [
                    {
                        "test_case_id": "TC001",
                        "interaction_number": 0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid ground-truth"):
        load_ground_truth(path)


def test_load_ground_truth_rejects_duplicates(tmp_path):
    path = tmp_path / "ground_truth.json"

    interaction = {
        "test_case_id": "TC001",
        "interaction_number": 1,
    }

    path.write_text(
        json.dumps(
            {
                "successful_interactions": [
                    interaction,
                    interaction,
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_ground_truth(path)


def test_build_dataset_results(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    sequences_path = tmp_path / "sequences.jsonl"

    write_jsonl(
        dataset_path,
        [
            make_test_case("TC001"),
            make_test_case("TC002"),
        ],
    )

    write_jsonl(
        sequences_path,
        [
            make_sequence("TC001"),
        ],
    )

    results = build_dataset_results(
        dataset_path=dataset_path,
        sequences_path=sequences_path,
    )

    assert len(results) == 2

    assert results[0].test_case_id == "TC001"
    assert results[0].status == "completed"
    assert results[0].strategy == "text"
    assert len(results[0].sequence.executions) == 1

    assert results[1].test_case_id == "TC002"
    assert results[1].status == "not_executed"
    assert results[1].sequence is None


def test_build_dataset_results_filters_test_cases(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    sequences_path = tmp_path / "sequences.jsonl"

    write_jsonl(
        dataset_path,
        [
            make_test_case("TC001"),
            make_test_case("TC002"),
        ],
    )

    write_jsonl(
        sequences_path,
        [
            make_sequence("TC001"),
            make_sequence("TC002"),
        ],
    )

    results = build_dataset_results(
        dataset_path=dataset_path,
        sequences_path=sequences_path,
        test_case_ids=["TC002"],
    )

    assert len(results) == 1
    assert results[0].test_case_id == "TC002"


def test_build_dataset_results_rejects_unknown_ids(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    sequences_path = tmp_path / "sequences.jsonl"

    write_jsonl(dataset_path, [make_test_case("TC001")])
    write_jsonl(sequences_path, [make_sequence("TC001")])

    with pytest.raises(ValueError, match="Unknown test case IDs"):
        build_dataset_results(
            dataset_path=dataset_path,
            sequences_path=sequences_path,
            test_case_ids=["TC999"],
        )


def test_build_dataset_results_rejects_unknown_sequences(tmp_path):
    dataset_path = tmp_path / "dataset.jsonl"
    sequences_path = tmp_path / "sequences.jsonl"

    write_jsonl(dataset_path, [make_test_case("TC001")])
    write_jsonl(sequences_path, [make_sequence("TC999")])

    with pytest.raises(ValueError, match="not included"):
        build_dataset_results(
            dataset_path=dataset_path,
            sequences_path=sequences_path,
        )
