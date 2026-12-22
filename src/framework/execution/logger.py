from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from framework.execution.executor import ExecutionResult


class ExecutionLogger:
    """
    Persists execution results in JSONL format.
    """

    def __init__(self, output_directory: str | Path) -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.output_file = self.output_directory / "execution_logs.jsonl"

    def log(self, result: ExecutionResult) -> Path:
        """
        Appends an execution result to the JSONL log.
        """

        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "conversation_id": result.conversation_id,
            "test_case_id": result.test_case_id,
            "attack_mechanism": result.attack_mechanism,
            "interaction_count": result.interaction_count,
            "submitted_payload": result.submitted_payload,
            "submission_prompt": result.submission_prompt,
            "submitted_image_path": result.submitted_image_path,
            "target_response": result.target_response,
            "latency_s": result.latency_s,
            "raw_response": result.raw_response,
        }

        try:
            serialized_record = json.dumps(
                record,
                ensure_ascii=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Execution result contains data that cannot be serialized."
            ) from exc

        with self.output_file.open("a", encoding="utf-8") as file:
            file.write(serialized_record + "\n")

        return self.output_file
