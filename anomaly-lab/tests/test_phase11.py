"""Phase 11 gates: retrodiction theorem + recombination squeeze (2026-07-20)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase10 import A_START, B_CONST, qsd_density, run_lightcone  # noqa: E402
from phase11 import (  # noqa: E402
    EPS_GRID, LNA_REC, Z_STAR, census_table, doob_density,
    killed_ou_laws, ks_against, p_cmb, p_sn_bridge, p_window,
    sn_bridge_kappa, survival_mf, theorem_r_mc, theta_shift)


# ---------------------------------------------------------- Theorem R
def test_retrodiction_exact_gaussian():
    """R1/R2 against direct Gaussian conditioning: for BM S(V) with
    Cov = min(Vi,Vj), E[S(V')|S(V0)=s0] = s0 V'/V0 (V'<V0) and s0
    (V'>V0); hence E[rho_L] = s0/V0 and s0/V' exactly."""
    v0, s0 = 2.0, 1.3
    for vp in (0.3, 1.1, 1.9):
        cond = min(vp, v0) / v0 * s0          # Cov(S', S0)/Var(S0) * s0
        pred = s0 / v0 if vp < v0 else s0 / vp
        assert cond / vp == pytest.approx(pred, rel=1e-12)
    for vp in (2.5, 4.0):
        cond = min(vp, v0) / v0 * s0
        assert cond / vp == pytest.approx(s0 / vp, rel=1e-12)


def test_retrodiction_mc():
    """Monte Carlo Brownian bridge: backward mean rho_L constant,
    forward mean rho_L ~ 1/V, both within 5%."""
    v, meas, pred, nsel = theorem_r_mc(n=200_000, seed=3)
    assert nsel > 5_000
    sel = v >= 0.2                            # skip the tiny-V noise floor
    rel = np.abs(meas[sel] / pred[sel] - 1)
    assert np.max(rel) < 0.05


# ------------------------------------------- killed-OU conditional laws
def test_interior_law_is_doob_squared():
    """At an interior time (surviving past AND future) the killed-OU law
    is D_nu1(x)^2, NOT the QSD; at the exit time it is the QSD.  The KS
    ordering discriminates the two."""
    b = 1.5
    x_mid, x_fin, _ = killed_ou_laws(b, n=120_000, tau_span=20.0,
                                     dtau=0.005, seed=5)
    assert len(x_mid) > 3_000
    xg = np.linspace(-b + 1e-6, 10, 3000)
    ks_mid_doob = ks_against(x_mid, xg, doob_density(b, xg))
    ks_mid_qsd = ks_against(x_mid, xg, qsd_density(b, xg))
    ks_fin_qsd = ks_against(x_fin, xg, qsd_density(b, xg))
    ks_fin_doob = ks_against(x_fin, xg, doob_density(b, xg))
    assert ks_mid_doob < 0.05
    assert ks_fin_qsd < 0.05
    assert ks_mid_doob < ks_mid_qsd     # interior prefers D^2
    assert ks_fin_qsd < ks_fin_doob     # exit prefers QSD


def test_pcmb_invariants():
    """P_CMB monotone in eps, vanishes with eps, bounded by 1."""
    b = 1.84
    vals = [p_cmb(b, e) for e in (0.001, 0.02, 0.05, 0.10, 0.5)]
    assert all(0 <= v <= 1 for v in vals)
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    assert vals[0] < 5e-3


def test_survival_and_window_sane():
    """Closed-form factors behave: S increases with b (deeper moat),
    P_win peaks at moderate b and collapses for large b."""
    assert survival_mf(0.5) < survival_mf(2.0) < survival_mf(5.0)
    assert p_window(6.0) < 1e-6                 # Gaussian collapse
    assert p_window(1.84) > 1e-3


# ----------------------------------------------------- SN bridge width
@pytest.fixture(scope="module")
def sn_data():
    from data_io import load_cut_sample
    return load_cut_sample()


def test_sn_bridge_kappa(sn_data):
    """kappa/b scaling is exact by construction; the b=1.84 width must
    land in the range that reproduces the Phase 10 measured pass rate
    (5.3%) to within a factor ~2: sigma_alpha in [0.1, 0.5]."""
    df, cov = sn_data
    kappa = sn_bridge_kappa(df, cov)
    sig = kappa / 1.84
    assert 0.10 < sig < 0.50
    p = p_sn_bridge(1.84, kappa)
    assert 0.02 < p < 0.15


def test_census_max_is_interior_and_small(sn_data):
    """The squeeze: the four-factor product has an interior maximum in b
    and even its best case is < 1e-4 at eps = 0.05."""
    df, cov = sn_data
    kappa = sn_bridge_kappa(df, cov)
    bs = np.linspace(0.4, 5.0, 24)
    rows = census_table(bs, kappa, eps_grid=(0.05,))
    p = np.array([r["P_0.05"] for r in rows])
    i = int(np.argmax(p))
    assert 0 < i < len(bs) - 1                  # interior maximum
    assert p[i] < 1e-4


# ------------------------------------------------- theta_* shape pipeline
def test_theta_pipeline_null(sn_data):
    """A constant-Lambda history must give Delta ln theta_* = 0 exactly
    (the calibration absorbs nothing, the shapes agree)."""
    df, cov = sn_data
    lna = np.arange(np.log(A_START), 0.0 + 1e-3, 2e-3)
    hist = np.full((len(lna), 3), 1 - 0.334)
    d = theta_shift(lna, hist, df, cov)
    assert np.max(np.abs(d)) < 1e-12


def test_theta_pipeline_detects_shape(sn_data):
    """A history that is constant on the SN range but carries 10% extra
    H^2 (in units of rho_m) beyond z=3 shrinks D_M(z_*) while leaving
    the SN range untouched, so Delta ln theta_* must come out POSITIVE
    at the percent level -- the shape test sees energy hidden above the
    SN range."""
    df, cov = sn_data
    lna = np.arange(np.log(A_START), 0.0 + 1e-3, 2e-3)
    z = 1 / np.exp(lna) - 1
    hist = np.where(z[:, None] > 3.0,
                    (1 - 0.334) + 0.1 * 0.334 * (1 + z[:, None]) ** 3,
                    1 - 0.334) * np.ones((1, 2))
    d = theta_shift(lna, hist, df, cov)
    assert (d > 5e-3).all()


# -------------------------------------------- integrator extension gates
def test_snapshot_rng_identity():
    """Snapshots and history options must not perturb the RNG stream:
    identical (mu, n, seed) runs agree realization-for-realization."""
    r1 = run_lightcone(0.10, 4000, seed=99)
    r2 = run_lightcone(0.10, 4000, seed=99, snapshot_lna=(LNA_REC, -3.0),
                       history_lna_start=np.log(A_START),
                       keep_history_for=np.arange(5))
    assert np.array_equal(r1["alive"], r2["alive"])
    assert np.allclose(r1["x_final"], r2["x_final"], equal_nan=True)
    assert r2["x_snap"].shape == (2, 4000)
    assert np.isclose(r2["snap_lna"][0], LNA_REC, atol=2e-3)


def test_snapshot_matches_final_at_zero():
    """A snapshot requested at lna = 0 equals x_final."""
    r = run_lightcone(0.10, 3000, seed=7, snapshot_lna=(0.0,))
    assert np.allclose(r["x_snap"][0], r["x_final"])


def test_decorrelation_bound():
    """OU autocorrelation over recombination -> today:
    (1+z_*)^(-3) < 1e-9, the factorization licence."""
    assert (1 + Z_STAR) ** -3 < 1e-9
