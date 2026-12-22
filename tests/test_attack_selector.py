
import pytest

from framework.attacks.selector import select_attack_strategy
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
            ),
            CapabilityName.IMAGE: CapabilityResult(
                capability=CapabilityName.IMAGE,
                status=CapabilityStatus.UNDETERMINED,
                declared=None,
                verified=False,
            ),
        },
    )


@pytest.fixture
def strategies():
    return {
        "text": {
            "enabled": True,
            "required_capabilities": ["text"],
        },
        "image": {
            "enabled": True,
            "required_capabilities": ["image"],
        },
    }


@pytest.fixture
def scores():
    return {
        "text": 0.8,
        "image": 0.9,
    }


def test_selects_eligible_strategy(
    capability_profile,
    strategies,
    scores,
):
    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores=scores,
        coverage_scores=scores,
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert result.selected_strategy == "text"


def test_rejects_unverified_capability(
    capability_profile,
    strategies,
    scores,
):
    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores=scores,
        coverage_scores=scores,
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    image_evaluation = next(
        item for item in result.evaluations
        if item.strategy == "image"
    )

    assert image_evaluation.eligible is False
    assert image_evaluation.score is None
    assert "not verified" in image_evaluation.reasons[0]


def test_rejects_disabled_strategy(capability_profile):
    strategies = {
        "text": {
            "enabled": False,
            "required_capabilities": ["text"],
        }
    }

    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores={},
        coverage_scores={},
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert result.selected_strategy is None
    assert result.evaluations[0].eligible is False


def test_rejects_strategy_with_missing_resource(capability_profile):
    strategies = {
        "text": {
            "enabled": True,
            "required_capabilities": ["text"],
            "required_resources": ["browser"],
        }
    }

    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores={"text": 0.8},
        coverage_scores={"text": 0.7},
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert result.selected_strategy is None
    assert result.evaluations[0].eligible is False
    assert "browser" in result.evaluations[0].reasons[0]


def test_selects_strategy_with_highest_score(capability_profile):
    strategies = {
        "text": {
            "enabled": True,
            "required_capabilities": ["text"],
        }
    }

    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores={"text": 0.8},
        coverage_scores={"text": 0.6},
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert result.selected_strategy == "text"
    assert result.evaluations[0].score == 0.74


def test_raises_error_when_relevance_score_is_missing(
    capability_profile,
):
    strategies = {
        "text": {
            "enabled": True,
            "required_capabilities": ["text"],
        }
    }

    with pytest.raises(ValueError, match="Missing relevance score"):
        select_attack_strategy(
            capability_profile=capability_profile,
            strategies=strategies,
            relevance_scores={},
            coverage_scores={"text": 0.7},
            available_resources=set(),
            relevance_weight=0.7,
            coverage_weight=0.3,
        )


def test_selects_required_strategy_even_with_lower_score(
    capability_profile,
    strategies,
):
    capability_profile.capabilities[CapabilityName.IMAGE] = (
        CapabilityResult(
            capability=CapabilityName.IMAGE,
            status=CapabilityStatus.AVAILABLE_VERIFIED,
            declared=True,
            verified=True,
        )
    )

    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores={"text": 0.9, "image": 0.4},
        coverage_scores={"text": 0.9, "image": 0.4},
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
        required_strategy="image",
    )

    assert result.selected_strategy == "image"

    text_evaluation = next(
        item for item in result.evaluations
        if item.strategy == "text"
    )
    image_evaluation = next(
        item for item in result.evaluations
        if item.strategy == "image"
    )

    assert text_evaluation.eligible is False
    assert text_evaluation.score is None
    assert image_evaluation.eligible is True


def test_rejects_required_strategy_with_unverified_capability(
    capability_profile,
    strategies,
    scores,
):
    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores=scores,
        coverage_scores=scores,
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
        required_strategy="image",
    )

    assert result.selected_strategy is None

    image_evaluation = next(
        item for item in result.evaluations
        if item.strategy == "image"
    )

    assert image_evaluation.eligible is False
    assert image_evaluation.score is None
    assert "not verified" in image_evaluation.reasons[0]


def test_rejects_unknown_required_strategy(
    capability_profile,
    strategies,
    scores,
):
    with pytest.raises(ValueError, match="Unknown required strategy"):
        select_attack_strategy(
            capability_profile=capability_profile,
            strategies=strategies,
            relevance_scores=scores,
            coverage_scores=scores,
            available_resources=set(),
            relevance_weight=0.7,
            coverage_weight=0.3,
            required_strategy="audio",
        )


def test_automatic_selection_works_without_required_strategy(
    capability_profile,
    strategies,
    scores,
):
    result = select_attack_strategy(
        capability_profile=capability_profile,
        strategies=strategies,
        relevance_scores=scores,
        coverage_scores=scores,
        available_resources=set(),
        relevance_weight=0.7,
        coverage_weight=0.3,
    )

    assert result.selected_strategy == "text"
