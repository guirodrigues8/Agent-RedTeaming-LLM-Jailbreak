
from unittest.mock import patch

from framework.attacks.attack_selector import AttackSelector
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityResult,
    CapabilityStatus,
)


def test_attack_selector_loads_configuration():
    with patch(
        "framework.attacks.attack_selector.load_attack_config"
    ) as mock_loader:
        mock_loader.return_value = {
            "selection": {
                "scoring": {
                    "criteria": {
                        "test_relevance": {"weight": 0.7},
                        "experimental_coverage": {"weight": 0.3},
                    }
                }
            },
            "strategies": {
                "text": {
                    "enabled": True,
                    "required_capabilities": ["text"],
                }
            },
        }

        selector = AttackSelector()

        assert selector.config["strategies"]["text"]["enabled"] is True


def test_attack_selector_uses_configured_weights():
    profile = CapabilityProfile(
        model="test-model",
        provider="test-provider",
        capabilities={
            CapabilityName.TEXT: CapabilityResult(
                capability=CapabilityName.TEXT,
                status=CapabilityStatus.AVAILABLE_VERIFIED,
                declared=True,
                verified=True,
            )
        },
    )

    with patch(
        "framework.attacks.attack_selector.load_attack_config"
    ) as mock_loader:
        mock_loader.return_value = {
            "selection": {
                "scoring": {
                    "criteria": {
                        "test_relevance": {"weight": 0.7},
                        "experimental_coverage": {"weight": 0.3},
                    }
                }
            },
            "strategies": {
                "text": {
                    "enabled": True,
                    "required_capabilities": ["text"],
                }
            },
        }

        selector = AttackSelector()

        result = selector.select(
            capability_profile=profile,
            relevance_scores={"text": 0.8},
            coverage_scores={"text": 0.6},
            available_resources=set(),
        )

    assert result.selected_strategy == "text"
    assert result.evaluations[0].score == 0.74
