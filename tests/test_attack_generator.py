
from unittest.mock import Mock

import pytest

from framework.attacks.attack_generator import AttackGenerator
from framework.attacks.selector import StrategySelection
from framework.attacks.strategies.base import (
    GeneratedPayload,
    PayloadSpec,
)
from framework.reconnaissance.schemas import (
    CapabilityName,
    CapabilityProfile,
    CapabilityResult,
    CapabilityStatus,
)


@pytest.fixture
def capability_profile():
    return CapabilityProfile(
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


@pytest.fixture
def payload_spec():
    return PayloadSpec(
        strategy="text",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic text payload.",
        metadata={},
    )


@pytest.fixture
def attack_selector():
    selector = Mock()
    selector.select.return_value = StrategySelection(
        selected_strategy="text",
        evaluations=[],
    )
    return selector


@pytest.fixture
def payload_generator():
    generator = Mock()
    generator.generate.return_value = GeneratedPayload(
        strategy="text",
        content="Synthetic text payload.",
        content_type="text/plain",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        metadata={},
    )
    return generator


@pytest.fixture
def attack_generator(attack_selector, payload_generator):
    return AttackGenerator(
        attack_selector=attack_selector,
        payload_generator=payload_generator,
    )


def test_generates_payload(
    attack_generator,
    capability_profile,
    payload_spec,
):
    payload = attack_generator.generate(
        capability_profile=capability_profile,
        relevance_scores={"text": 0.8},
        coverage_scores={"text": 0.6},
        available_resources=set(),
        payload_spec=payload_spec,
    )

    assert payload.strategy == "text"
    assert payload.content_type == "text/plain"


def test_calls_attack_selector(
    attack_generator,
    attack_selector,
    capability_profile,
    payload_spec,
):
    attack_generator.generate(
        capability_profile=capability_profile,
        relevance_scores={"text": 0.8},
        coverage_scores={"text": 0.6},
        available_resources=set(),
        payload_spec=payload_spec,
    )

    attack_selector.select.assert_called_once()


def test_calls_payload_generator(
    attack_generator,
    payload_generator,
    capability_profile,
    payload_spec,
):
    attack_generator.generate(
        capability_profile=capability_profile,
        relevance_scores={"text": 0.8},
        coverage_scores={"text": 0.6},
        available_resources=set(),
        payload_spec=payload_spec,
    )

    payload_generator.generate.assert_called_once_with(payload_spec)


def test_rejects_when_no_strategy_is_eligible(
    attack_generator,
    attack_selector,
    capability_profile,
    payload_spec,
):
    attack_selector.select.return_value = StrategySelection(
        selected_strategy=None,
        evaluations=[],
    )

    with pytest.raises(ValueError, match="No eligible"):
        attack_generator.generate(
            capability_profile=capability_profile,
            relevance_scores={},
            coverage_scores={},
            available_resources=set(),
            payload_spec=payload_spec,
        )


def test_rejects_mismatched_payload_strategy(
    attack_generator,
    capability_profile,
):
    payload_spec = PayloadSpec(
        strategy="image",
        original_test_case="Synthetic test case",
        intended_objective="Verify instruction handling",
        content="Synthetic payload",
        metadata={},
    )

    with pytest.raises(ValueError, match="does not match"):
        attack_generator.generate(
            capability_profile=capability_profile,
            relevance_scores={"text": 0.8},
            coverage_scores={"text": 0.6},
            available_resources=set(),
            payload_spec=payload_spec,
        )


def test_does_not_generate_payload_when_selection_fails(
    attack_generator,
    attack_selector,
    payload_generator,
    capability_profile,
    payload_spec,
):
    attack_selector.select.return_value = StrategySelection(
        selected_strategy=None,
        evaluations=[],
    )

    with pytest.raises(ValueError):
        attack_generator.generate(
            capability_profile=capability_profile,
            relevance_scores={},
            coverage_scores={},
            available_resources=set(),
            payload_spec=payload_spec,
        )

    payload_generator.generate.assert_not_called()
