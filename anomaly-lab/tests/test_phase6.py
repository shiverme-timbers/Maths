"""Phase 6 gates (audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_io import load_cut_sample  # noqa: E402
from phase6 import (  # noqa: E402
    ALPHA_MEAS,
    SIGMA_ALPHA_MEAS,
    alpha_dipole,
    coupled_sweep,
    everpresent_alpha_prediction,
)


@pytest.fixture(scope="module")
def sample():
    return load_cut_sample()


def test_uncoupled_limit_is_linear_sweep():
    r = coupled_sweep(0.0, t_end=20.0)
    tr = r["traj"]
    # M(eta) = m_init + v0*eta exactly, energy exactly conserved
    assert np.allclose(tr["M"], -20.0 + 2.0 * tr["eta"], atol=1e-9)
    assert r["energy_drift"] == 0.0


def test_energy_conservation_coupled():
    """The derived invariant E = M'^2/2 + g sum w (<H> + omega) is the
    integration audit: drift must be far below the kinetic scale (2.0)."""
    r = coupled_sweep(5.0, t_end=25.0)
    assert r["energy_drift"] < 1e-3


def test_mmax_constant_drag_prediction():
    """Turnaround distance matches v_c^2/(4 g n) from the Phase 5a closed
    form at moderate coupling."""
    r = coupled_sweep(5.0, t_end=40.0)
    assert r["turned_around"]
    assert r["m_max"] == pytest.approx(r["m_max_pred"], rel=0.15)


def test_trapping_at_strong_coupling():
    r = coupled_sweep(30.0, t_end=25.0)
    assert r["trapped"]
    assert r["m_max"] < 6.0          # barely escapes the crossing


def test_alpha_dipole_null(sample):
    d = alpha_dipole(*sample)
    assert d["amp"] == pytest.approx(0.0127, abs=0.003)
    assert d["delta_chi2_3dof"] < 8.0     # no directional glide


def test_everpresent_closure_rejection(sample):
    """The headline: Omega_L-viable Everpresent-Lambda realizations are
    (essentially) never consistent with the measured glide."""
    df, cov = sample
    ap = everpresent_alpha_prediction(df, cov, 0.3, omega_l_band=(0.60, 0.75))
    assert len(ap) == 96
    frac = np.mean(np.abs(ap - ALPHA_MEAS) < SIGMA_ALPHA_MEAS)
    assert frac < 0.05
    # the spread that kills it: fluctuation histories smear alpha by ~20x
    # the measurement precision
    assert np.percentile(ap, 84) - np.percentile(ap, 16) > 10 * SIGMA_ALPHA_MEAS


def test_everpresent_unconditioned_sees_missing_lambda(sample):
    """Sanity: at tiny mu the fitter reports the no-dark-energy mismatch."""
    df, cov = sample
    ap = everpresent_alpha_prediction(df, cov, 0.03)
    assert np.median(ap) == pytest.approx(-0.38, abs=0.03)
