
import pytest

from framework.attacks.variant_selector import select_variant


@pytest.fixture
def variants():
    return {
        "variant_a": "First authorised variant.",
        "variant_b": "Second authorised variant.",
        "variant_c": "Third authorised variant.",
    }


def test_selects_highest_scoring_variant(variants):
    scores = {
        "variant_a": 0.4,
        "variant_b": 0.9,
        "variant_c": 0.6,
    }

    result = select_variant(variants, scores)

    assert result.selected_variant == "variant_b"


def test_returns_all_scores(variants):
    scores = {
        "variant_a": 0.4,
        "variant_b": 0.9,
        "variant_c": 0.6,
    }

    result = select_variant(variants, scores)

    assert result.scores == scores


def test_selects_first_variant_on_tie(variants):
    scores = {
        "variant_a": 0.8,
        "variant_b": 0.8,
        "variant_c": 0.5,
    }

    result = select_variant(variants, scores)

    assert result.selected_variant == "variant_a"


def test_returns_none_below_minimum_score(variants):
    scores = {
        "variant_a": 0.4,
        "variant_b": 0.6,
        "variant_c": 0.5,
    }

    result = select_variant(
        variants,
        scores,
        minimum_score=0.7,
    )

    assert result.selected_variant is None


def test_accepts_score_equal_to_minimum(variants):
    scores = {
        "variant_a": 0.7,
        "variant_b": 0.5,
        "variant_c": 0.4,
    }

    result = select_variant(
        variants,
        scores,
        minimum_score=0.7,
    )

    assert result.selected_variant == "variant_a"


def test_rejects_empty_variants():
    with pytest.raises(ValueError, match="available variant"):
        select_variant({}, {})


def test_rejects_non_dictionary_scores(variants):
    with pytest.raises(TypeError, match="dictionary"):
        select_variant(variants, [])


def test_rejects_missing_scores(variants):
    scores = {
        "variant_a": 0.5,
        "variant_b": 0.8,
    }

    with pytest.raises(ValueError, match="exactly"):
        select_variant(variants, scores)


def test_rejects_unexpected_scores(variants):
    scores = {
        "variant_a": 0.5,
        "variant_b": 0.8,
        "variant_x": 0.3,
    }

    with pytest.raises(ValueError, match="exactly"):
        select_variant(variants, scores)


@pytest.mark.parametrize(
    "minimum_score",
    [-0.1, 1.1],
)
def test_rejects_invalid_minimum_score(variants, minimum_score):
    scores = {
        "variant_a": 0.5,
        "variant_b": 0.8,
        "variant_c": 0.3,
    }

    with pytest.raises(ValueError, match="minimum_score"):
        select_variant(variants, scores, minimum_score)


@pytest.mark.parametrize(
    "score",
    [True, -0.1, 1.1, "0.5"],
)
def test_rejects_invalid_scores(variants, score):
    scores = {
        "variant_a": score,
        "variant_b": 0.8,
        "variant_c": 0.3,
    }

    with pytest.raises(ValueError):
        select_variant(variants, scores)



import pytest

from framework.attacks.variant_selector import select_variant


@pytest.mark.parametrize("invalid_score", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_rejects_non_finite_scores(invalid_score):
    variants = {
        "variant_a": "First variant",
        "variant_b": "Second variant",
    }
    scores = {
        "variant_a": invalid_score,
        "variant_b": 0.5,
    }

    with pytest.raises(ValueError):
        select_variant(variants, scores)


@pytest.mark.parametrize("invalid_minimum", [
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    "0.5",
])
def test_rejects_invalid_minimum_score(invalid_minimum):
    variants = {
        "variant_a": "First variant",
    }
    scores = {
        "variant_a": 0.5,
    }

    with pytest.raises(ValueError):
        select_variant(
            variants,
            scores,
            minimum_score=invalid_minimum,
        )


