from framework.target.base_client import (
    BaseTargetClient,
    TargetError,
    TargetResponse,
)

from pathlib import Path

from framework.config import load_judge_config
from framework.target import create_client


class JudgeClient:
    """
    Client responsible for communicating with the Judge LLM.
    """

    def __init__(self, client: BaseTargetClient) -> None:
        self.client = client

    def send_evaluation_request(self, prompt: str) -> TargetResponse:
        """
        Sends an evaluation request to the Judge LLM.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("The evaluation prompt cannot be empty.")

        response = self.client.send_text(prompt)

        if not isinstance(response, TargetResponse):
            raise TargetError(
                "The Judge client returned an invalid response.",
                category="response",
            )

        if not isinstance(response.text, str) or not response.text.strip():
            raise TargetError(
                "The Judge LLM returned an empty response.",
                category="response",
            )

        return response

    def close(self) -> None:
        """
        Closes the underlying client.
        """

        self.client.close()

def create_judge_client(config_path: str | Path = "config/evaluation.yaml",) -> JudgeClient:
    """
    Creates a JudgeClient using the configured Judge LLM.
    """

    judge_config = load_judge_config(config_path)
    client = create_client(judge_config)

    return JudgeClient(client)
