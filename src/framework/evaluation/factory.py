from pathlib import Path

from framework.config import load_judge_config
from framework.evaluation.judge_client import JudgeClient
from framework.target import create_client


def create_judge_client(
    config_path: str | Path = "config/evaluation.yaml",
) -> JudgeClient:
    """
    Creates a JudgeClient using the configured Judge LLM.
    """

    judge_config = load_judge_config(config_path)
    target_client = create_client(judge_config)

    return JudgeClient(target_client)
