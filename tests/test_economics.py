import numpy as np
import pytest

from inspection.economics import choose, evaluate, expected_cost, sweep

COST = {"p": .02, "fp": 10, "tn": 0, "fn": 200, "tp": 5, "volume": 10000}


def test_extreme_policy_costs():
    assert expected_cost(0, 1, COST) == pytest.approx(4)
    assert expected_cost(1, 0, COST) == pytest.approx(9.9)
    assert expected_cost(0, 0, COST) == pytest.approx(.1)


def test_exact_sweep_with_ties():
    result = sweep([0, 0, 1, 1], [1, 2, 2, 3], COST)
    assert list(result.threshold) == [-np.inf, 1, 2, 3, np.inf]
    assert result.iloc[0].fp == 2
    assert result.iloc[-1].fn == 2
    assert result.iloc[2].tp == 2
    assert choose(result, "economic").threshold == 3


def test_observed_and_projected_cost_are_distinct():
    result = evaluate([0, 0, 1, 1], [0, 1, 0, 1], COST)
    assert result["observed_cost"] == 215
    assert result["expected_cost"] == pytest.approx(6.95)
    assert result["production_cost"] == pytest.approx(69500)



def test_reference_policies_cover_scores_outside_validation_range():
    curve = sweep([0, 0, 1, 1], [1, 2, 2, 3], COST)
    scores = np.array([0.5, 2, 2, 4])
    np.testing.assert_array_equal(scores >= curve.threshold.iloc[0], [True]*4)
    np.testing.assert_array_equal(scores >= curve.threshold.iloc[-1], [False]*4)
    np.testing.assert_array_equal(scores >= 2, [False, True, True, True])
    assert not (scores >= 1)[0]
