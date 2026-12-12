import pytest

from inspection.uncertainty import clopper_pearson


@pytest.mark.parametrize(("count", "upper_percent"), [(12, 26.46), (13, 24.71), (19, 17.65)])
def test_exact_boundary_intervals(count, upper_percent):
    lo, hi = clopper_pearson(0, count)
    assert lo == 0
    assert 100*hi == pytest.approx(upper_percent, abs=.01)
    full_lo, full_hi = clopper_pearson(count, count)
    assert full_hi == 1
    assert full_lo == pytest.approx(1-hi)


def test_exact_interval_interior_and_invalid_count():
    lo, hi = clopper_pearson(2, 10)
    assert lo == pytest.approx(.0252107, abs=1e-7)
    assert hi == pytest.approx(.5560955)
    with pytest.raises(ValueError):
        clopper_pearson(0, 0)
