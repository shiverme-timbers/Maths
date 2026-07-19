"""Phase 4 gates: curved 1+1 Ledger prototype (audited 2026-07-19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase4_curved_ledger import (  # noqa: E402
    curved_rescaling_check,
    ledger,
    lz_flat_check,
)


def test_lz_four_decimals():
    """Flat-space Landau-Zener exponent to 4 decimals (full resolution)."""
    p, p_lz = lz_flat_check(deltas=(0.5,))
    assert abs(p[0] - p_lz[0]) < 1e-4


def test_lz_fast_all_gaps():
    """Reduced-resolution check across gaps (cheap CI gate)."""
    p, p_lz = lz_flat_check(deltas=(0.3, 0.5, 0.7), n_steps=60_000)
    assert np.max(np.abs(p - p_lz)) < 5e-4


def test_curved_rescaling():
    """ln P scales as 1/a(eta_c): curvature rescales the LZ exponent."""
    ratio, target = curved_rescaling_check(a_c=0.5, n_steps=60_000)
    assert ratio == pytest.approx(target, rel=0.01)


def test_parity_ledger_machine_zero():
    """Parity-even background books zero net chirality to machine precision.

    This must hold at ANY integration accuracy - the cancellation is a
    symmetry of the discretized problem, not a numerical limit.
    """
    n5, pbar = ledger(0.0, n_steps=20_000)
    assert abs(n5) < 1e-13
    assert 0.5 < pbar < 1.0          # crossings actually transferred


def test_parity_violation_linear_leakage():
    """N5(delta_pv) is linear at small delta_pv on a tilted background."""
    n5_1, _ = ledger(0.001, n_steps=60_000)
    n5_3, _ = ledger(0.003, n_steps=60_000)
    assert n5_1 != 0
    assert n5_3 / n5_1 == pytest.approx(3.0, rel=0.05)
    assert abs(n5_1) == pytest.approx(2.94e-5, rel=0.1)
