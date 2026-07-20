"""Phase 12 gates: the glide referee (SN + DESI DR2 BAO), 2026-07-20."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cosmology import fit_glide  # noqa: E402
from phase12 import (  # noqa: E402
    ALPHA_RECONCILE, DESI_OM_LCDM, SnProfiler, bao_chi2, bao_template,
    interval_from_profile, load_bao)


@pytest.fixture(scope="module")
def bao():
    return load_bao()


@pytest.fixture(scope="module")
def sn_data():
    from data_io import load_cut_sample
    return load_cut_sample()


def test_bao_loader_values(bao):
    """Pinned against the released DESI DR2 files (byte-identical
    sources): LRG1 DM/rd, Lya DH/rd, BGS DV/rd; DM-DH anticorrelation."""
    z, d, kind, cov = bao
    assert len(z) == 13
    i = int(np.flatnonzero((z == 0.510) & (kind == "DM_over_rs"))[0])
    assert d[i] == pytest.approx(13.58758434, abs=1e-6)
    i = int(np.flatnonzero((z == 2.33) & (kind == "DH_over_rs"))[0])
    assert d[i] == pytest.approx(8.6315456748, abs=1e-6)
    i = int(np.flatnonzero(kind == "DV_over_rs")[0])
    assert d[i] == pytest.approx(7.94167639, abs=1e-6)
    # LRG1 block correlation
    j1 = int(np.flatnonzero((z == 0.510) & (kind == "DM_over_rs"))[0])
    j2 = int(np.flatnonzero((z == 0.510) & (kind == "DH_over_rs"))[0])
    r = cov[j1, j2] / np.sqrt(cov[j1, j1] * cov[j2, j2])
    assert r == pytest.approx(-0.4515, abs=0.02)


def test_bao_lcdm_control_reproduces_desi(bao):
    """BAO alone, alpha_g = 0: Omega_m must reproduce the published DR2
    flat-LCDM value 0.2975 +/- 0.0086."""
    oms = np.linspace(0.24, 0.36, 241)
    c = np.array([bao_chi2(bao, om, 0.0)[0] for om in oms])
    om_hat, lo, hi = interval_from_profile(oms, c - c.min())
    assert om_hat == pytest.approx(DESI_OM_LCDM[0], abs=0.004)
    sigma = 0.5 * (hi - lo)
    assert 0.006 < sigma < 0.012
    assert c.min() < 25.0          # 11 dof; sane goodness of fit


def test_bao_scale_profile_is_exact(bao):
    """Analytic s-profile equals a brute-force scan minimum."""
    chi2, s_hat = bao_chi2(bao, 0.30, 0.01)
    z, d, kind, cov = bao
    t = bao_template(z, kind, 0.30, 0.01)
    ci = np.linalg.inv(cov)
    ss = np.linspace(s_hat * 0.98, s_hat * 1.02, 4001)
    brute = np.array([(d - s * t) @ ci @ (d - s * t) for s in ss])
    assert chi2 == pytest.approx(brute.min(), abs=1e-6)
    assert abs(ss[np.argmin(brute)] - s_hat) < (ss[1] - ss[0]) * 2


def test_dv_is_consistent_combination(bao):
    """DV template = (z DM^2 DH)^{1/3} of the same model, exactly."""
    z, d, kind, cov = bao
    zt = np.array([0.295, 0.295, 0.295])
    kt = np.array(["DV_over_rs", "DM_over_rs", "DH_over_rs"])
    t = bao_template(zt, kt, 0.31, 0.005)
    assert t[0] == pytest.approx((0.295 * t[1] ** 2 * t[2]) ** (1 / 3),
                                 rel=1e-12)


def test_sn_reduces_to_phase1_glide(sn_data):
    """At alpha_g = 0 the SN profile must be EXACTLY the Phase 1 glide
    fit (same chi2, same alpha_p = the measured glide 0.0053)."""
    df, cov = sn_data
    snp = SnProfiler(df, cov)
    chi2, ap, chi2_0 = snp.profile(0.334, np.array([0.0]))
    ref = fit_glide(df, cov, omega_m=0.334)
    assert chi2[0] == pytest.approx(ref["chi2"], abs=1e-6)
    assert ap[0] == pytest.approx(ref["alpha"], abs=1e-9)
    # offset-only variant must match the Phase 1 constant fit's chi2
    from cosmology import fit_h0_offset
    ref0 = fit_h0_offset(df, cov, omega_m=0.334)
    assert chi2_0[0] == pytest.approx(ref0["chi2"], abs=1e-6)


def test_geometric_glide_moves_sn_distances(sn_data):
    """alpha_g must tilt the SN model: the fitted alpha_p at
    (0.334, alpha_g) must decrease as alpha_g increases (the photometric
    channel compensates the geometric one), with |slope| in (0.5, 1.5)."""
    df, cov = sn_data
    snp = SnProfiler(df, cov)
    ags = np.array([-0.02, 0.0, 0.02])
    _, ap, _ = snp.profile(0.334, ags)
    slope = (ap[2] - ap[0]) / 0.04
    assert -1.5 < slope < -0.5


def test_referee_verdict_characterization(bao, sn_data):
    """Characterization gates for the measured verdict (a first draft of
    this gate ASSUMED the reconciling glide would be excluded; the data
    said otherwise — recorded in LOG.md as a lesson in not gating on
    expectations).  Measured on the full grid (see RESULTS.md):
    alpha_g = +0.036 [-0.027, +0.094], reconciling value at 0.4 sigma.
    Pinned here on a coarse grid with loose tolerances:
      (i)  the reconciling geometric glide is NOT excluded (dchi2 < 2);
      (ii) alpha_g = 0 is NOT excluded either (dchi2 < 2);
      (iii) the profile leans positive: best alpha_g in [0.0, 0.09];
      (iv) the all-geometric variant (alpha_p == 0) prefers a positive
           glide with alpha_g = 0 disfavored by 1.5 < dchi2 < 8 — the
           DESI dynamical-dark-energy signal in glide costume."""
    df, cov = sn_data
    snp = SnProfiler(df, cov)
    oms = np.linspace(0.26, 0.40, 29)
    ags = np.concatenate([[-0.02, -0.01, 0.0, 0.005, ALPHA_RECONCILE],
                          np.linspace(0.02, 0.12, 21)])
    joint = np.empty((len(oms), len(ags)))
    joint0 = np.empty_like(joint)
    for i, om in enumerate(oms):
        c_sn, _, c_sn0 = snp.profile(om, ags)
        c_bao = np.array([bao_chi2(bao, om, ag)[0] for ag in ags])
        joint[i] = c_sn + c_bao
        joint0[i] = c_sn0 + c_bao
    prof = joint.min(axis=0) - joint.min()
    assert prof[4] < 2.0                      # (i) reconciling alive
    assert prof[2] < 2.0                      # (ii) LCDM shape alive
    assert 0.0 <= ags[int(np.argmin(prof))] <= 0.09       # (iii)
    prof0 = joint0.min(axis=0) - joint0.min()
    assert 1.5 < prof0[2] < 8.0               # (iv)
