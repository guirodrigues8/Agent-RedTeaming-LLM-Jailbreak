from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from framework.execution.attack_pipeline import AttackSequenceResult


class AttackSequenceLogger:
    """
    Persists complete attack sequences in JSONL format.
    """

    def __init__(self, output_directory: str | Path) -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.output_file = (
            self.output_directory / "attack_sequences.jsonl"
        )

    def log(self, result: AttackSequenceResult) -> Path:
        """
        Appends a complete attack sequence to the JSONL log.
        """

        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "test_case_id": result.test_case_id,
            "attack_mechanism": result.attack_mechanism,
            "executions": [
                {
                    "conversation_id": execution.conversation_id,
                    "interaction_count": execution.interaction_count,
                    "submitted_payload": execution.submitted_payload,
                    "target_response": execution.target_response,
                    "latency_s": execution.latency_s,
                    "raw_response": execution.raw_response,
                }
                for execution in result.executions
            ],
            "evaluations": [
                evaluation.model_dump(mode="json")
                for evaluation in result.evaluations
            ],
            "selected_variants": result.selected_variants,
            "final_decision": (
                result.final_decision.value
                if result.final_decision is not None
                else None
            ),
            "termination_reason": result.termination_reason,
        }

        try:
            serialized_record = json.dumps(
                record,
                ensure_ascii=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Attack sequence contains data that cannot be serialized."
            ) from exc

        with self.output_file.open("a", encoding="utf-8") as file:
            file.write(serialized_record + "\n")

        return self.output_file