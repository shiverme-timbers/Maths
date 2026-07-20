"""Phase 15 gates: the w0-wa ladder, 2026-07-20."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase12 import SnProfiler, bao_template, load_bao  # noqa: E402
from phase13 import CMB_ICOV, CMB_MEAN, REF, sound_horizon, z_star_hs  # noqa: E402
from phase15 import (  # noqa: E402
    CAL15_STAR, C_KM_S, CplLadder, DESI_PUB, bao_template_cpl, f10_exact,
    leg_low_cpl, sn_profile_cpl, summarize)


@pytest.fixture(scope="module")
def stack():
    from data_io import load_cut_sample
    bao = load_bao()
    df, cov = load_cut_sample()
    return bao, SnProfiler(df, cov)


def test_reduces_to_lcdm(stack):
    """(w0, wa) = (-1, 0) must reproduce the Phase 12 machinery exactly:
    SN chi2 to 1e-6 and BAO template to 1e-12."""
    bao, snp = stack
    c, ap, c0 = sn_profile_cpl(snp, 0.334, -1.0, [0.0])
    c_ref, ap_ref, c0_ref = snp.profile(0.334, np.array([0.0]))
    assert c[0] == pytest.approx(c_ref[0], abs=1e-6)
    assert ap[0] == pytest.approx(ap_ref[0], abs=1e-9)
    assert c0[0] == pytest.approx(c0_ref[0], abs=1e-6)
    z, d, kind, cov = bao
    t = bao_template_cpl(z, kind, 0.31, -1.0, 0.0)
    t_ref = bao_template(z, kind, 0.31, 0.0)
    assert np.allclose(t, t_ref, rtol=1e-12)


def test_closure_calibration():
    """CAL15 is a small correction and the distance-prior chi2 vanishes
    at the Planck reference through the phase 15 leg split."""
    assert 0.99 < CAL15_STAR < 1.01
    h, ob = REF["h"], REF["ob"]
    om = REF["om_h2"] / h ** 2
    zs = z_star_hs(ob, REF["om_h2"])
    dm = (C_KM_S / 100.0) * (leg_low_cpl(om, -1.0, 0.0) / h
                             + f10_exact(REF["om_h2"], zs))
    rs = CAL15_STAR * sound_horizon(zs, ob, REF["om_h2"])
    v = np.array([100 * np.sqrt(om) * h / C_KM_S * dm,
                  np.pi * dm / rs, ob]) - CMB_MEAN
    assert float(v @ CMB_ICOV @ v) < 0.5


def test_sn_informativeness_scoping(stack):
    """The refined Finding 1: in the CPL plane the drift nuisance cuts
    the SN information by a large factor (> 5x) but does NOT silence it
    (residual span > 3): the total silencing of Phase 14 is exact only
    for the glide/tilt direction."""
    _, snp = stack
    free, frozen = [], []
    for w0 in (-1.2, -0.9, -0.6):
        c, _, c0 = sn_profile_cpl(snp, 0.31, w0, np.linspace(-1.6, 0.6, 12))
        free.append(c)
        frozen.append(c0)
    span_free = float(np.max(free) - np.min(free))
    span_frozen = float(np.max(frozen) - np.min(frozen))
    assert span_frozen / span_free > 5.0
    assert span_free > 3.0


def test_validation_against_published(stack):
    """No-SH0ES, drift-frozen must land near the published DESI
    DR2+CMB+Pantheon+ w0waCDM point (-0.838, -0.62) — coarse grid,
    generous window (|dw0| < 0.2, |dwa| < 0.45) — and prefer CPL over
    LCDM by dchi2 in [2, 12]."""
    bao, snp = stack
    lad = CplLadder(bao, snp)
    om_g = np.linspace(0.28, 0.34, 7)
    w0_g = np.linspace(-1.2, -0.5, 15)
    wa_g = np.linspace(-1.4, 0.4, 10)
    cube, h_at = lad.chi2_cube(use_shoes=False, sn_variant="frozen",
                               om_grid=om_g, w0_grid=w0_g, wa_grid=wa_g)
    s = summarize(cube, h_at, w0_grid=w0_g, wa_grid=wa_g, om_grid=om_g)
    assert abs(s["w0"] - DESI_PUB[0]) < 0.2
    assert abs(s["wa"] - DESI_PUB[1]) < 0.45
    assert 2.0 < s["d_lcdm"] < 12.0
