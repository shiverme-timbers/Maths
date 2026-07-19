"""Phase 2 characterization pins (values produced and audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from data_io import load_cut_sample  # noqa: E402
from phase2 import (  # noqa: E402
    SIGMA_ALPHA_TARGET,
    fisher_forecast,
    jackknife_by_survey,
    joint_h0_om_alpha,
    profile_omega_m,
    sky_dipole,
)


@pytest.fixture(scope="module")
def sample():
    return load_cut_sample()


@pytest.fixture(scope="module")
def profile(sample):
    return profile_omega_m(*sample)


def test_omega_m_profile_endpoints(profile):
    lo = profile.iloc[0]
    hi = profile.iloc[-1]
    assert lo["alpha"] == pytest.approx(-0.0407, abs=0.002)
    assert hi["alpha"] == pytest.approx(+0.0569, abs=0.002)
    # sigma_alpha is Omega_m independent (design does not depend on Om)
    assert profile["sigma_alpha"].std() < 1e-12


def test_joint_fit_reports_flat_profile(profile):
    joint = joint_h0_om_alpha(profile)
    assert not joint["omega_m_constrained"]           # Delta-chi2 < 1 over grid
    assert joint["chi2_span_over_grid"] == pytest.approx(0.26, abs=0.05)
    assert joint["dalpha_dom"] == pytest.approx(0.81, abs=0.03)
    assert joint["om_where_glide_reconciles"] == pytest.approx(0.343, abs=0.005)


def test_jackknife(sample):
    jk = jackknife_by_survey(*sample)
    assert len(jk) == 20                              # 20 surveys in the cut
    assert jk["n_dropped"].sum() == 1371
    flagged = set(jk.loc[jk["flag"], "idsurvey"])
    assert flagged == {10, 100}
    assert jk["dalpha_over_sigma"].abs().max() < 0.75  # nothing dominates


def test_sky_dipole(sample):
    dip = sky_dipole(*sample)
    assert dip["dipole_mag"] == pytest.approx(0.0191, abs=0.002)
    # not significant: Delta-chi2 for 3 dof well under the 2-sigma ~ 8.0
    assert dip["delta_chi2_3dof"] < 8.0


def test_fisher_forecast(sample):
    fc, F0, m = fisher_forecast(*sample)
    n = dict(zip(fc["sigma_mu"], fc["n_needed"]))
    assert n[0.05] == 12
    assert n[0.10] == 45
    assert n[0.30] == 402
    # each solution actually reaches the target
    assert (fc["sigma_alpha_at_nmax"] <= SIGMA_ALPHA_TARGET).all()
    # scaling sanity: for N large, sigma_alpha ~ sigma_mu / sqrt(N),
    # so N(0.30)/N(0.10) should approach (0.30/0.10)^2 = 9 from below
    assert 7.5 < n[0.30] / n[0.10] <= 9.5


def test_glide_predictions():
    """The reconciling glide's predicted H0-inferences at z=4 and z=10."""
    assert 73.423 * 5 ** -0.0122 == pytest.approx(71.99, abs=0.02)
    assert 73.423 * 11 ** -0.0122 == pytest.approx(71.30, abs=0.02)
