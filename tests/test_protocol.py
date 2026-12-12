import numpy as np
import yaml

from inspection.spc import simulated_spc
from inspection.economics import choose, sweep


def test_validation_threshold_unchanged_by_test_scores():
    cfg = yaml.safe_load(open("inspection/ui/config.yml"))
    threshold = choose(sweep([0, 1], [0.2, 0.8], cfg["cost"]), "economic").threshold
    assert threshold == 0.8
    np.testing.assert_array_equal(np.array([0.9, 0.7, 0.8]) >= threshold, [True, False, True])


def test_simulated_limits_use_stable_validation_expectation():
    cost = {"p": .02}
    policy = {"val_fpr": .01, "val_fnr": .1, "fpr": .03, "fnr": .15}
    rows, trials = simulated_spc("bottle", "baseline", policy, cost)
    q = .98*.01 + .02*.9
    expected_ucl = q + 3*np.sqrt(q*(1-q)/200)
    assert all(abs(row["ucl"]-expected_ucl) < 1e-12 for row in rows)
    assert all(row["prevalence"]==.02 for row in rows if row["batch"]<20)
    assert len(trials)==300
