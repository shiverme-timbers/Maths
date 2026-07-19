"""Phase 3 pins and machinery validation (seeded runs; audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase3 import OM0, fit_w0wa, in_band, run_realizations, BAND_SPEC  # noqa: E402


def test_w0wa_recovery_on_synthetic_cpl():
    """The estimator must recover a known smooth w(a) = w0 + wa(1-a)."""
    lna = np.arange(np.log(0.25), 1e-9, 2e-3)
    a = np.exp(lna)
    w0t, wat = -0.75, -0.86
    lnrho = np.cumsum(np.concatenate(
        [[0], -3 * (1 + w0t + wat * (1 - a[:-1])) * np.diff(lna)]))
    res = {"lna_fit": lna,
           "rho_l_hist": np.exp(lnrho)[:, None] * np.ones((1, 2)),
           "alive": np.ones(2, bool)}
    w0, wa = fit_w0wa(res)
    assert w0[0] == pytest.approx(w0t, abs=0.005)
    assert wa[0] == pytest.approx(wat, abs=0.005)


def test_tracking_scaling():
    """rho_L should track matter: typical |rho_L|/rho_m grows as a^(3/4).

    In the matter era V = (2/9) a^4.5 / sqrt(Om0), so mu sqrt(V)/V over
    Om0 a^-3 is proportional to a^0.75.  Checked at small mu where
    back-reaction on H is negligible.
    """
    res = run_realizations(0.01, n_real=400)
    hist = res["rho_l_hist"]           # covers z<3, i.e. a in [0.25, 1]
    a = np.exp(res["lna_fit"])
    rho_m = OM0 * a ** -3
    ratio = np.std(hist, axis=1) / rho_m
    slope = np.polyfit(np.log(a), np.log(ratio), 1)[0]
    assert slope == pytest.approx(0.75, abs=0.1)


def test_reference_run_mu03():
    """Pins for the seeded mu=0.3 run (the headline configuration)."""
    res = run_realizations(0.3)
    assert res["n_crunch"] == 642
    ol = res["omega_l"][np.isfinite(res["omega_l"])]
    assert np.median(ol) == pytest.approx(0.544, abs=0.02)
    assert ((ol > 0.3) & (ol < 0.95)).mean() > 0.7


def test_desi_band_rarely_threaded():
    """The headline null: <2% of surviving realizations land in the band."""
    res = run_realizations(0.3)
    w0, wa = fit_w0wa(res)
    frac, n_ok = in_band(w0, wa, BAND_SPEC)
    assert n_ok > 300
    assert frac < 0.02


def test_no_crunch_at_small_mu():
    res = run_realizations(0.01, n_real=200)
    assert res["n_crunch"] == 0
