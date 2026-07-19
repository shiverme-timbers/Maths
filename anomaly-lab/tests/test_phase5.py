"""Phase 5 gates + the executable immutability statements (2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cosmology import gls, mu_model  # noqa: E402
from data_io import load_cut_sample  # noqa: E402
from phase5 import (  # noqa: E402
    SIGMA_ALPHA_TARGET,
    _anchor_moments,
    _existing_fisher,
    alpha_information_density,
    calibration_table,
    pumped_density_single,
    sigma_alpha_with_calibration,
    single_z_floor,
)


@pytest.fixture(scope="module")
def sample():
    return load_cut_sample()


@pytest.fixture(scope="module")
def F0(sample):
    return _existing_fisher(*sample)


def test_h0ref_invariance(sample):
    """Layer-0 immutability, executable: the GLS H0 cannot depend on the
    reference value, because a reference change shifts all residuals by a
    constant absorbed exactly by the offset column."""
    df, cov = sample
    z_hd = df["zHD"].to_numpy()
    z_hel = df["zHEL"].to_numpy()
    mu_obs = df["MU_SH0ES"].to_numpy()
    X = np.ones((len(z_hd), 1))
    h0 = []
    for ref in (60.0, 70.0, 85.0):
        r = mu_obs - mu_model(z_hd, z_hel, 0.334, h0=ref)
        beta, _, _ = gls(X, r, cov)
        h0.append(ref * 10.0 ** (-beta[0] / 5.0))
    assert abs(h0[0] - h0[1]) < 1e-9
    assert abs(h0[2] - h0[1]) < 1e-9


def test_mode_sum_closed_form():
    """Continuum limit n = v^{3/2}/(8 pi^3), verified by exact evolution."""
    n_num, n_closed, _, _ = pumped_density_single(n_steps=60_000)
    assert n_num / n_closed == pytest.approx(1.0, abs=0.02)


def test_calibration_n_penalty(F0):
    tab = calibration_table(F0)
    n = dict(zip(tab["sigma_cal"], tab["n_needed"]))
    assert n[0.0] == 45                     # matches Phase 2d
    assert n[0.02] == 659                   # ~15x penalty, no hard floor
    assert np.isfinite(tab["sigma_alpha_floor"]).all()
    assert (tab["sigma_alpha_floor"] < 1e-4).all()   # spread -> no floor


def test_single_z_floor_blocks_target(F0):
    """A single-redshift anchor population at sigma_cal = 0.02 can NEVER
    reach the target, at any N."""
    floor = single_z_floor(F0, 10.0, 0.02)
    assert floor > SIGMA_ALPHA_TARGET
    assert floor == pytest.approx(0.00411, abs=3e-4)


def test_design_crossover(F0):
    """Leverage wins small programs; spread is mandatory for the win."""
    g10 = 5 * np.log10(11.0)
    x = np.array([-1.0, g10, 1.0])
    mom_z10 = np.outer(x, x)
    mom_uni = _anchor_moments()
    s_z10_small = sigma_alpha_with_calibration(F0, 45, 0.10, 0.02, mom_z10)
    s_uni_small = sigma_alpha_with_calibration(F0, 45, 0.10, 0.02, mom_uni)
    assert s_z10_small < s_uni_small        # N=45: deep placement wins
    s_z10_big = sigma_alpha_with_calibration(F0, 5000, 0.10, 0.02, mom_z10)
    s_uni_big = sigma_alpha_with_calibration(F0, 5000, 0.10, 0.02, mom_uni)
    assert s_uni_big < s_z10_big            # N=5000: spread wins
    assert s_z10_big > SIGMA_ALPHA_TARGET   # ...and z10-only never gets there
    assert s_uni_big < SIGMA_ALPHA_TARGET


def test_alpha_information_density(sample):
    info = alpha_information_density(*sample)
    frac = dict(zip(info["z_max"], info["info_frac"]))
    assert frac[0.15] < 0.05                # low-z sample nearly blind to alpha
    assert frac[0.5] == pytest.approx(0.53, abs=0.03)
