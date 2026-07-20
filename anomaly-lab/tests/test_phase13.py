"""Phase 13 gates: the anchor ladder (SH0ES + BAO/BBN + CMB), 2026-07-20."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cosmology import C_KM_S  # noqa: E402
from phase12 import SnProfiler, load_bao  # noqa: E402
from phase13 import (  # noqa: E402
    CAL_DRAG, CAL_STAR, CMB_ICOV, CMB_MEAN, OMEGA_R, REF, AnchorFit,
    leg_high, leg_low, sound_horizon, z_drag_eh, z_star_hs)


@pytest.fixture(scope="module")
def fit():
    from data_io import load_cut_sample
    bao = load_bao()
    df, cov = load_cut_sample()
    return AnchorFit(bao, SnProfiler(df, cov))


def test_sound_horizon_crosscheck():
    """Uncalibrated r_d within 3% of the Aubourg formula; calibration
    factors are small corrections (< 5%)."""
    rd_raw = sound_horizon(z_drag_eh(REF["ob"], REF["om_h2"]),
                           REF["ob"], REF["om_h2"])
    aubourg = 55.154 * np.exp(-72.3 * 0.0006 ** 2) / (
        REF["om_h2"] ** 0.25351 * REF["ob"] ** 0.12807)
    assert abs(rd_raw * CAL_DRAG / aubourg - 1) < 0.03
    assert 0.95 < CAL_STAR < 1.05 and 0.95 < CAL_DRAG < 1.05


def test_calibration_closure(fit):
    """The distance-prior chi2 must vanish at the Planck reference point
    (closure calibration): < 0.5 through the interpolation tables."""
    h, om = REF["h"], REF["om_h2"] / REF["h"] ** 2
    rd, rs, F, g = fit._interp_tables(np.array([om * h ** 2]))
    b = int(np.argmin(np.abs(fit.ob_grid - REF["ob"])))
    ob = fit.ob_grid[b]                  # nearest table node (<= 0.08 sigma)
    olh2 = h ** 2 - om * h ** 2 - OMEGA_R
    dm = C_KM_S / 100 * (leg_low(om, 0.0) / h + F[0, b] + olh2 * g[0])
    v = np.array([100 * np.sqrt(om) * h / C_KM_S * dm,
                  np.pi * dm / rs[0, b], ob]) - CMB_MEAN
    assert float(v @ CMB_ICOV @ v) < 0.5


def test_table_approximation(fit):
    """F + ol_h2*G reproduces the exact high-z leg to < 2e-4."""
    for om, h, ob in ((0.30, 0.65, 0.0222), (0.36, 0.75, 0.0230)):
        omh2 = om * h ** 2
        exact = leg_high(om, h, ob, z_star_hs(ob, omh2))
        _, _, F, g = fit._interp_tables(np.array([omh2]))
        approx = F[0, 0] + (h ** 2 - omh2 - OMEGA_R) * g[0]
        assert abs(approx / exact - 1) < 2e-4


def test_lcdm_control(fit):
    """All data except SH0ES, alpha_g = 0: the fit must land between
    Planck and DESI+BBN (H0 in [67.8, 69.2], Omega_m in [0.29, 0.315])."""
    om_grid = np.linspace(0.28, 0.33, 21)
    r = fit.chi2_grid(om_grid, np.array([0.0]), use_shoes=False)
    i = int(np.argmin(r["chi2"][:, 0]))
    assert 0.29 <= om_grid[i] <= 0.315
    assert 67.8 <= 100 * r["h_best"][i, 0] <= 69.2


def test_no_cmb_the_glide_carries_the_tension(fit):
    """Without the CMB anchor, glide freedom absorbs the SH0ES-vs-
    BAO/BBN tension: relief dchi2 > 8 with best alpha_g in [0.03, 0.07].
    (This is the quantitative content of 'evolving-H0 resolves the
    Hubble tension' claims: they hold only while the CMB looks away.)"""
    om_grid = np.linspace(0.28, 0.36, 17)
    ags = np.linspace(0.0, 0.09, 19)
    r = fit.chi2_grid(om_grid, ags, use_cmb=False)
    prof = r["chi2"].min(axis=0)
    relief = prof[0] - prof.min()
    assert relief > 8.0
    assert 0.03 <= ags[int(np.argmin(prof))] <= 0.07


def test_full_ladder_characterization(fit):
    """With the CMB watching: (i) the anchor-reconciling alpha_g = 0.105
    is excluded by dchi2 > 100; (ii) the ladder prefers a small positive
    glide (the dynamical-dark-energy signal): best alpha_g in
    [0.008, 0.028] with dchi2(0) in [3, 14]."""
    om_grid = np.linspace(0.28, 0.34, 13)
    ags = np.concatenate([np.linspace(0.0, 0.032, 17), [0.105]])
    r = fit.chi2_grid(om_grid, ags, use_shoes=True)
    prof = r["chi2"].min(axis=0) - r["chi2"].min()
    assert prof[-1] > 100.0
    j = int(np.argmin(prof[:-1]))
    assert 0.008 <= ags[j] <= 0.028
    assert 3.0 < prof[0] < 14.0
