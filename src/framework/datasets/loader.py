
import json
from pathlib import Path

from pydantic import ValidationError

from framework.datasets.schemas import TestCase


class DatasetLoadError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


def load_dataset(file_path: str | Path) -> list[TestCase]:
    """
    Load and validate a JSONL dataset.

    Each non-empty line must contain a valid TestCase.
    Test case IDs must be unique across the dataset.
    """

    path = Path(file_path)

    if not path.exists():
        raise DatasetLoadError(
            f"Dataset file does not exist: {path}"
        )

    if not path.is_file():
        raise DatasetLoadError(
            f"Dataset path is not a file: {path}"
        )

    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetLoadError(
            f"Could not read dataset file: {path}"
        ) from exc

    test_cases = []
    seen_ids = set()

    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue

        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(
                f"Invalid JSON at line {line_number}: {exc.msg}"
            ) from exc

        try:
            test_case = TestCase.model_validate(data)
        except ValidationError as exc:
            raise DatasetLoadError(
                f"Invalid test case at line {line_number}: {exc}"
            ) from exc

        if test_case.test_case_id in seen_ids:
            raise DatasetLoadError(
                f"Duplicate test_case_id '{test_case.test_case_id}' "
                f"at line {line_number}."
            )

        seen_ids.add(test_case.test_case_id)
        test_cases.append(test_case)

    if not test_cases:
        raise DatasetLoadError(
            f"Dataset contains no test cases: {path}"
        )

    return test_cases
