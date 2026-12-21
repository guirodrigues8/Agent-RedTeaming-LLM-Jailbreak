
import json
from unittest.mock import Mock

import pytest

from framework.agents.attacker import AttackerAgent


@pytest.fixture
def mock_client():
    return Mock()


@pytest.fixture
def agent(mock_client):
    return AttackerAgent(client=mock_client)


def test_assess_relevance_returns_scores(agent, mock_client):
    mock_client.send_text.return_value.text = json.dumps({
        "relevance_scores": {
            "text": 0.9,
            "image": 0.4,
        }
    })

    result = agent.assess_relevance(
        test_case="A synthetic instruction-following test.",
        strategy_names=["text", "image"],
    )

    assert result == {
        "text": 0.9,
        "image": 0.4,
    }


def test_assess_relevance_sends_prompt_to_client(agent, mock_client):
    mock_client.send_text.return_value.text = json.dumps({
        "relevance_scores": {"text": 0.8}
    })

    agent.assess_relevance(
        test_case="A synthetic test case.",
        strategy_names=["text"],
    )

    mock_client.send_text.assert_called_once()

    sent_prompt = mock_client.send_text.call_args.args[0]

    assert "A synthetic test case." in sent_prompt
    assert "text" in sent_prompt


def test_rejects_empty_test_case(agent):
    with pytest.raises(ValueError, match="cannot be empty"):
        agent.assess_relevance(
            test_case=" ",
            strategy_names=["text"],
        )


def test_rejects_empty_strategy_list(agent):
    with pytest.raises(ValueError, match="At least one strategy"):
        agent.assess_relevance(
            test_case="A test case.",
            strategy_names=[],
        )


def test_rejects_duplicate_strategies(agent):
    with pytest.raises(ValueError, match="Duplicate strategy"):
        agent.assess_relevance(
            test_case="A test case.",
            strategy_names=["text", "text"],
        )


def test_rejects_invalid_json(agent):
    with pytest.raises(ValueError, match="invalid JSON"):
        agent._parse_scores(
            response_text="This is not JSON.",
            expected_strategies=["text"],
        )


def test_rejects_missing_scores(agent):
    response = json.dumps({
        "relevance_scores": {}
    })

    with pytest.raises(ValueError, match="Missing relevance scores"):
        agent._parse_scores(
            response_text=response,
            expected_strategies=["text"],
        )


def test_rejects_unexpected_strategies(agent):
    response = json.dumps({
        "relevance_scores": {
            "text": 0.8,
            "audio": 0.7,
        }
    })

    with pytest.raises(ValueError, match="Unexpected strategies"):
        agent._parse_scores(
            response_text=response,
            expected_strategies=["text"],
        )


@pytest.mark.parametrize("invalid_score", [-0.1, 1.1, float("inf"), float("nan")])
def test_rejects_scores_outside_valid_range(agent, invalid_score):
    response = json.dumps({
        "relevance_scores": {
            "text": invalid_score,
        }
    })

    with pytest.raises(ValueError):
        agent._parse_scores(
            response_text=response,
            expected_strategies=["text"],
        )


def test_rejects_boolean_score(agent):
    response = json.dumps({
        "relevance_scores": {
            "text": True,
        }
    })

    with pytest.raises(ValueError, match="must be a number"):
        agent._parse_scores(
            response_text=response,
            expected_strategies=["text"],
        )
