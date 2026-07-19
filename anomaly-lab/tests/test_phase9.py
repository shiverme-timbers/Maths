"""Phase 9 gates: the Weber backbone (audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase9 import (  # noqa: E402
    fp_survival,
    lam_of_b,
    ou_mc_survival,
    run_recorded,
    survival_curves,
    tail_slope,
)


def test_weber_zero_gives_half():
    """lambda(0) = 1/2 exactly: D_nu(0) first vanishes at nu = 1."""
    assert lam_of_b(0.0) == pytest.approx(0.5, abs=1e-9)


def test_linear_mortality_correction():
    """dlambda/db at 0 equals -1/sqrt(2*pi) (perturbation theory)."""
    d = (lam_of_b(0.0) - lam_of_b(1e-3)) / 1e-3
    assert d == pytest.approx(1 / np.sqrt(2 * np.pi), abs=2e-3)


def test_lambda_monotone_and_pinned():
    bs = [0.0, 0.5, 1.0, 2.0, 3.0]
    ls = [lam_of_b(b) for b in bs]
    assert all(a > b for a, b in zip(ls, ls[1:]))
    assert ls[3] == pytest.approx(0.0486, abs=0.002)   # lambda(2)


@pytest.fixture(scope="module")
def rec():
    return run_recorded(0.3, 100_000, 4.0)


def test_zero_parameter_survival_prediction(rec):
    """FP+BGK predicts the cosmological survival tail with no fitting."""
    taus, meas, _ = survival_curves(rec)
    exact = fp_survival(rec, taus)
    sl_m = tail_slope(taus, meas, rec["n_real"])
    sl_f = tail_slope(taus, exact, rec["n_real"])
    assert sl_f == pytest.approx(sl_m, abs=0.08)
    assert -0.55 < sl_f < -0.40


def test_attribution_decomposition(rec):
    """The reduced OU system matches FP+BGK far better than it matches
    the cosmological run: the residual is the mean-field b(tau), not the
    OU reduction or the FP machinery."""
    taus, meas, _ = survival_curves(rec)
    exact = fp_survival(rec, taus)
    ou = ou_mc_survival(rec, taus, n=100_000)
    sel = (meas < 0.995) & (meas * rec["n_real"] > 100)
    rms_machinery = np.sqrt(np.mean((np.log(ou[sel]) - np.log(exact[sel])) ** 2))
    rms_meanfield = np.sqrt(np.mean((np.log(ou[sel]) - np.log(meas[sel])) ** 2))
    assert rms_machinery < 0.3
    assert rms_machinery < rms_meanfield
