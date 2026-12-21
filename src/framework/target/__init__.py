
from framework.target.base_client import (
    BaseTargetClient,
    TargetError,
    TargetResponse,
)

from framework.target.api_client import APIClient


def create_client(target) -> BaseTargetClient:
    """
    Creates the appropriate client for the configured target.
    """

    if target.client_type == "api":
        return APIClient(target)

    raise ValueError(
        f"Unsupported client type: {target.client_type}"
    )


__all__ = [
    "BaseTargetClient",
    "TargetError",
    "TargetResponse",
    "APIClient",
    "create_client",
]
