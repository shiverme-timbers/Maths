"""Phase 7 gates: the volume-exponent measurement (audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_io import load_cut_sample  # noqa: E402
from phase7 import (  # noqa: E402
    DLNA,
    chi2_profile,
    deterministic_alpha,
    measure_p,
    run_smoothed,
    solve_background,
    w_eff_of,
)


@pytest.fixture(scope="module")
def sample():
    return load_cut_sample()


@pytest.fixture(scope="module")
def profile(sample):
    return chi2_profile(*sample)


def test_w_eff_identity():
    """w_eff = -1 + (p/3) dlnV/dlna must hold to numerical precision."""
    bg = solve_background(0.3)
    w_num = w_eff_of(bg, 0.3)
    w_ana = -1.0 + 0.1 * np.gradient(np.log(bg["v"]), DLNA)
    assert np.nanmax(np.abs((w_num - w_ana)[50:-50])) < 1e-10


def test_p_zero_recovers_lcdm_chi2(sample, profile):
    """The p=0 member IS flat LCDM: its chi2 must match Phase 1's
    constant-offset fit (0.8831 * 1370 = 1209.8)."""
    chi2_p0 = float(np.interp(0.0, profile["p"], profile["chi2"]))
    assert chi2_p0 == pytest.approx(1209.8, abs=2.0)


def test_volume_exponent_measurement(profile):
    """The headline: p = -0.009 +/- 0.039; Everpresent p=1/2 at 17 sigma."""
    m = measure_p(profile)
    assert m["p_hat"] == pytest.approx(-0.009, abs=0.01)
    assert m["sigma_p"] == pytest.approx(0.039, abs=0.006)
    assert m["nsigma_everpresent"] == pytest.approx(17.2, abs=1.0)


def test_exclusion_robust_to_omega_m(sample):
    """p_hat drifts with Om (degenerate, reported honestly) but the
    exclusion of p = 1/2 does not."""
    df, cov = sample
    grid = np.linspace(-0.35, 0.60, 96)
    for om in (0.28, 0.40):
        m = measure_p(chi2_profile(df, cov, p_grid=grid, omega_m=om))
        assert m["nsigma_everpresent"] > 15.0


def test_deterministic_drift_alpha(sample):
    """The p=1/2 drift alone puts the glide ~17 sigma from measurement,
    independently corroborating the chi2-profile exclusion."""
    a = deterministic_alpha(*sample)
    assert a == pytest.approx(-0.2546, abs=0.01)


def test_tracking_bound():
    """Past f_s = 4/9 e-folds the memory outlives matter dilution and
    Omega_L -> 1 unconditionally: no smoothing window exists up there."""
    res = run_smoothed(0.3, 2.0, n_real=200)
    ol = res["omega_l"][np.isfinite(res["omega_l"])]
    assert np.median(ol) > 0.99
    assert ((ol > 0.60) & (ol < 0.75)).sum() == 0


def test_smoothing_cannot_save(sample):
    """Below the bound, smoothing converges onto the dead drift: pass
    rate stays under 10% and the median approaches -0.25."""
    df, cov = sample
    from phase7 import ALPHA_MEAS, SIGMA_ALPHA_MEAS, closure_alpha
    res = run_smoothed(0.3, 0.3, n_real=1000)
    ap = closure_alpha(df, cov, res)
    assert len(ap) > 100
    assert np.mean(np.abs(ap - ALPHA_MEAS) < SIGMA_ALPHA_MEAS) < 0.10
    assert -0.30 < np.median(ap) < -0.08
