"""Phase 10 gates: light-cone Model 1 closed-form theory (2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase10 import (  # noqa: E402
    ALPHA_MEAS,
    B_CONST,
    SIGMA_ALPHA_MEAS,
    closure_alpha_from_history,
    qsd_density,
    run_lightcone,
    volume_law_check,
)
from phase9 import lam_of_b  # noqa: E402


def test_L1_volume_law_and_L2_clock():
    """V_lc = (3 pi/55) t^4 and dlnV/dlna = 6, exactly (matter era)."""
    ratio, slope = volume_law_check()
    assert ratio == pytest.approx(1.0, abs=0.01)
    assert slope == pytest.approx(6.0, abs=0.01)


def test_shape_integral_is_1_over_660():
    """The cone-shape integral int_0^1 u^2 (1-u^{1/3})^3 du = 1/660."""
    u = np.linspace(0, 1, 200_001)
    val = np.trapezoid(u ** 2 * (1 - u ** (1 / 3)) ** 3, u)
    assert val == pytest.approx(1 / 660, rel=1e-5)


@pytest.fixture(scope="module")
def run01():
    return run_lightcone(0.10, 50_000)


def test_L3_constant_boundary(run01):
    """Empirical boundary matches b = 0.18398/mu in the matter era."""
    b_emp = np.nanmedian(run01["b_mean"][200:2000])
    assert b_emp == pytest.approx(B_CONST / 0.10, rel=0.05)


def test_mortality_rate_high_mu():
    """At mu = 0.25 (fast mortality, weak feedback) the measured decay
    rate matches -6 lambda(b) from the Weber zeros within 15%."""
    res = run_lightcone(0.25, 50_000)
    sel = slice(200, 2600)
    r = np.polyfit(res["lna"][sel], np.log(res["surv_frac"][sel]), 1)[0]
    lam = lam_of_b(B_CONST / 0.25 + 0.5826 * np.sqrt(6 * 2e-3))
    assert r == pytest.approx(-6 * lam, rel=0.15)


def test_mortality_feedback_low_mu(run01):
    """At mu = 0.10 the self-moat feedback (near-crunch universes deepen
    their own boundary) suppresses mortality below mean-field: measured
    rate between 40% and 80% of the killed-OU prediction."""
    sel = slice(200, 2600)
    r = np.polyfit(run01["lna"][sel], np.log(run01["surv_frac"][sel]), 1)[0]
    lam = lam_of_b(B_CONST / 0.10 + 0.5826 * np.sqrt(6 * 2e-3))
    assert 0.40 < r / (-6 * lam) < 0.80


def test_qsd_bulk(run01):
    """Survivor x-distribution matches the b-boundary QSD in the bulk."""
    b = B_CONST / 0.10
    x = run01["x_final"][run01["alive"]]
    xg = np.linspace(-b + 1e-3, 8, 1200)
    p = qsd_density(b, xg)
    cdf = np.cumsum(p) * (xg[1] - xg[0])
    xs = np.sort(x)
    ks = np.max(np.abs(np.arange(1, len(xs) + 1) / len(xs)
                       - np.interp(xs, xg, cdf)))
    assert ks < 0.08


def test_reconciliation_glide_pass_rate(run01):
    """Viable light-cone universes occasionally pass the SN glide test
    (unlike the comoving variant's 0/96): pass rate in (0.5%, 15%)."""
    keep = np.flatnonzero(np.isfinite(run01["omega_l"])
                          & (run01["omega_l"] > 0.60)
                          & (run01["omega_l"] < 0.75))
    assert len(keep) > 300
    res_h = run_lightcone(0.10, 50_000, keep_history_for=keep)
    ap = closure_alpha_from_history(res_h, keep)
    assert len(ap) > 300
    frac = np.mean(np.abs(ap - ALPHA_MEAS) < SIGMA_ALPHA_MEAS)
    assert 0.005 < frac < 0.15
