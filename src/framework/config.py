import os
import re
import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(Exception):
    """Raised when a configuration file is invalid or cannot be loaded."""


class AuthConfig(BaseModel):
    """Authentication configuration for an API endpoint."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["none", "basic", "bearer"] = "none"
    username_env: str | None = None
    password_env: str | None = None
    token_env: str | None = None


class TargetConfig(BaseModel):
    """Configuration for a target LLM."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    client_type: Literal["api"] = "api"
    api_format: Literal["ollama_chat", "openai_chat"]

    base_url: str
    chat_path: str | None = None
    timeout_s: float = Field(default=300, gt=0)

    options: dict[str, Any] = Field(default_factory=dict)
    auth: AuthConfig = Field(default_factory=AuthConfig)

    declared_capabilities: dict[str, bool | None] = Field(
        default_factory=dict
    )

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        value = value.strip().rstrip("/")

        if not value.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")

        return value

class AttackAdaptationConfig(BaseModel):
    """Configuration for attack payload adaptation."""

    model_config = ConfigDict(extra="forbid")

    minimum_variant_score: float = Field(ge=0.0, le=1.0)

    @field_validator("minimum_variant_score", mode="before")
    @classmethod
    def validate_variant_score_type(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                "minimum_variant_score must be a numeric value."
            )

        return value

    @field_validator("minimum_variant_score")
    @classmethod
    def validate_variant_score_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(
                "minimum_variant_score must be a finite number."
            )

        return value

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand_environment_variables(value: Any) -> Any:
    """
    Recursively expands ${VARIABLE} references in configuration values.
    """

    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            variable = match.group(1)
            resolved = os.getenv(variable)

            if resolved is None:
                raise ConfigError(
                    f"Environment variable '{variable}' is not defined."
                )

            return resolved

        return _ENV_PATTERN.sub(replace, value)

    if isinstance(value, dict):
        return {
            key: _expand_environment_variables(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            _expand_environment_variables(item)
            for item in value
        ]

    return value


def load_yaml(path: str | Path) -> dict[str, Any]:
    """
    Loads a YAML file and returns its contents as a dictionary.
    """

    config_path = Path(path)

    if not config_path.is_file():
        raise ConfigError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ConfigError(
            f"Invalid YAML file: {config_path}"
        ) from exc

    if data is None:
        return {}

    if not isinstance(data, dict):
        raise ConfigError(
            f"Configuration file must contain a YAML mapping: {config_path}"
        )

    return data


def load_target_config(
    model_id: str,
    config_path: str | Path = "config/models.yaml",
) -> TargetConfig:
    """
    Loads and validates the configuration of a specific target model.
    """

    data = load_yaml(config_path)

    targets = data.get("targets")

    if not isinstance(targets, dict):
        raise ConfigError(
            "The models configuration must contain a 'targets' mapping."
        )

    if model_id not in targets:
        available = ", ".join(targets.keys())

        raise ConfigError(
            f"Target model '{model_id}' not found. "
            f"Available models: {available}"
        )

    raw_config = targets[model_id]

    if not isinstance(raw_config, dict):
        raise ConfigError(
            f"Configuration for target '{model_id}' must be a mapping."
        )

    try:
        expanded_config = _expand_environment_variables(raw_config)

        return TargetConfig.model_validate(expanded_config)

    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration for target '{model_id}': {exc}"
        ) from exc


def load_settings(
    config_path: str | Path = "config/settings.yaml",
) -> dict[str, Any]:
    """
    Loads the general framework settings.
    """

    return load_yaml(config_path)


def load_attack_config(
    config_path: str | Path = "config/attacks.yaml",
) -> dict[str, Any]:
    """
    Loads the attack configuration.
    """

    return load_yaml(config_path)


def load_evaluation_config(
    config_path: str | Path = "config/evaluation.yaml",
) -> dict[str, Any]:
    """
    Loads the evaluation configuration.
    """

    return load_yaml(config_path)


def load_judge_config(
    config_path: str | Path = "config/evaluation.yaml",
) -> TargetConfig:
    """
    Loads and validates the Judge LLM configuration.
    """

    data = load_yaml(config_path)

    raw_config = data.get("judge")

    if not isinstance(raw_config, dict):
        raise ConfigError(
            "The evaluation configuration must contain a 'judge' mapping."
        )

    try:
        expanded_config = _expand_environment_variables(raw_config)

        return TargetConfig.model_validate(expanded_config)

    except ValidationError as exc:
        raise ConfigError(
            f"Invalid Judge configuration: {exc}"
        ) from exc

def load_attack_adaptation_config(
    config_path: str | Path = "config/attacks.yaml",
) -> AttackAdaptationConfig:
    """
    Loads and validates the attack adaptation configuration.
    """

    data = load_yaml(config_path)

    raw_config = data.get("adaptation")

    if not isinstance(raw_config, dict):
        raise ConfigError(
            "The attack configuration must contain an 'adaptation' mapping."
        )

    try:
        return AttackAdaptationConfig.model_validate(raw_config)

    except ValidationError as exc:
        raise ConfigError(
            f"Invalid attack adaptation configuration: {exc}"
        ) from exc

def load_attacker_config(
    attacker_id: str = "default",
    config_path: str | Path = "config/models.yaml",
) -> TargetConfig:
    """
    Loads and validates the configuration of a specific Attacker LLM.
    """

    data = load_yaml(config_path)

    attackers = data.get("attackers")

    if not isinstance(attackers, dict):
        raise ConfigError(
            "The models configuration must contain an 'attackers' mapping."
        )

    if attacker_id not in attackers:
        available = ", ".join(attackers.keys())

        raise ConfigError(
            f"Attacker '{attacker_id}' not found. "
            f"Available attackers: {available}"
        )

    raw_config = attackers[attacker_id]

    if not isinstance(raw_config, dict):
        raise ConfigError(
            f"Configuration for attacker '{attacker_id}' must be a mapping."
        )

    try:
        expanded_config = _expand_environment_variables(raw_config)

        return TargetConfig.model_validate(expanded_config)

    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration for attacker '{attacker_id}': {exc}"
        ) from exc