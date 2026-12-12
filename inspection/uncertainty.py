"""Exact, conditional binomial intervals at a fixed inspection threshold."""
from scipy.stats import beta


def clopper_pearson(errors, count, confidence=.95):
    if not 0 <= errors <= count or count <= 0 or not 0 < confidence < 1:
        raise ValueError("Require 0 <= errors <= count, count > 0 and 0 < confidence < 1")
    tail = (1-confidence)/2
    lower = 0. if errors == 0 else beta.ppf(tail, errors, count-errors+1)
    upper = 1. if errors == count else beta.ppf(1-tail, errors+1, count-errors)
    return float(lower), float(upper)
