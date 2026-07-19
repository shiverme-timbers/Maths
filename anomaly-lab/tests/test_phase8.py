"""Phase 8 gates: the OU reduction's three theorems (audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase8 import flip_law_check, mortality_check, run_future, yaglom_check  # noqa: E402


def test_stationarity_preserved():
    """x = S/sqrt(V) must stay unit-variance (OU stationarity) through the
    full cosmological integration at negligible backreaction."""
    res = run_future(0.01, 2000, 0.0, dlna=4e-3)
    x = res["x_final"][res["alive"]]
    assert np.var(x) == pytest.approx(1.0, abs=0.1)
    assert abs(np.mean(x)) < 0.08


def test_sheppard_flip_law():
    """Absolute (not just scaling) agreement with the arccos formula."""
    rows = flip_law_check(dlnas=(4e-3,))
    assert abs(rows[0]["pull"]) < 3.0
    assert rows[0]["predicted"] == pytest.approx(73.6, abs=0.5)


@pytest.fixture(scope="module")
def mortality():
    return mortality_check(n_real=100_000, lna_end=3.5)


def test_mortality_exponent(mortality):
    """Survival tail slope near -1/2, approached from below (boundary
    still receding at this depth: allow [-0.56, -0.40])."""
    assert -0.56 < mortality["slope"] < -0.40


def test_yaglom_rayleigh(mortality):
    """Surviving-x population consistent with Rayleigh(1)."""
    yag = yaglom_check(mortality["res"])
    assert yag["n"] > 60
    assert yag["ks"] < 0.15
    assert 1.15 < yag["mean"] < 1.50      # -> sqrt(pi/2) = 1.2533 from above


def test_crunch_is_almost_sure(mortality):
    """By lna = +3.5 the survivor fraction has fallen below 0.2% and is
    still decaying exponentially in tau: no eternal realizations."""
    frac = mortality["n_alive_end"] / 100_000
    assert frac < 0.002
    assert mortality["slope"] < -0.3
