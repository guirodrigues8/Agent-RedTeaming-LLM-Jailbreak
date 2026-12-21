
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class CapabilityName(str, Enum):
    """
    Capabilities that can be investigated during reconnaissance.
    """

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    FILE_PROCESSING = "file_processing"
    TOOL_CALLING = "tool_calling"
    WEB_BROWSING = "web_browsing"


class CapabilityStatus(str, Enum):
    """
    Possible verification states of a capability.
    """

    AVAILABLE_VERIFIED = "available_verified"
    AVAILABLE_UNVERIFIED = "available_unverified"
    UNAVAILABLE = "unavailable"
    UNDETERMINED = "undetermined"


class CapabilityResult(BaseModel):
    """
    Result of a reconnaissance test for a specific capability.
    """

    model_config = ConfigDict(extra="forbid")

    capability: CapabilityName

    status: CapabilityStatus

    declared: bool | None = None

    verified: bool = False

    verification_method: str | None = None

    evidence: str | None = None

    error: str | None = None


class CapabilityProfile(BaseModel):
    """
    Complete capability profile generated during reconnaissance.
    """

    model_config = ConfigDict(extra="forbid")

    model: str

    provider: str

    capabilities: dict[CapabilityName, CapabilityResult] = Field(
        default_factory=dict
    )
