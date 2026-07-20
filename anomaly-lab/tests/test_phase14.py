"""Phase 14 gates: ownership audit of the dynamical-DE preference."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from phase12 import SnProfiler, load_bao  # noqa: E402
from phase13 import AnchorFit  # noqa: E402
from phase14 import AG_GRID, OM_GRID, TRACER_BLOCKS, drop_bao, fit_stats  # noqa: E402


@pytest.fixture(scope="module")
def stack():
    from data_io import load_cut_sample
    bao = load_bao()
    df, cov = load_cut_sample()
    snp = SnProfiler(df, cov)
    return bao, snp, AnchorFit(bao, snp)


def test_drop_bao_bookkeeping(stack):
    bao, _, _ = stack
    for name, idx in TRACER_BLOCKS.items():
        z, d, kind, cov = drop_bao(bao, idx)
        assert len(z) == 13 - len(idx)
        assert cov.shape == (len(z), len(z))
    all_idx = sorted(i for v in TRACER_BLOCKS.values() for i in v)
    assert all_idx == list(range(13))          # blocks partition the data


def test_sn_carry_no_glide_information_with_drift_freedom(stack):
    """THE audit finding: with the photometric drift alpha_p profiled,
    the SN chi2 is flat along alpha_g (< 0.05 over the audit grid);
    with alpha_p frozen the same data carry > 5.  The supernova
    contribution to dynamical-dark-energy evidence in this ladder is
    entirely conditional on assuming zero standardization drift."""
    _, snp, _ = stack
    grids_free, grids_fixed = [], []
    for om in OM_GRID:
        c, _, c0 = snp.profile(om, AG_GRID)
        grids_free.append(c)
        grids_fixed.append(c0)
    free = np.array(grids_free)
    fixed = np.array(grids_fixed)
    span_free = free.max() - free.min()      # over the whole (om, ag) grid
    span_fixed = fixed.max() - fixed.min()
    assert span_free < 0.3                   # measured 0.14
    assert span_fixed > 5.0                  # measured 14.0
    assert span_fixed / span_free > 20.0
    # and along alpha_g at fixed Om the flattening is ~100x
    j = len(OM_GRID) // 2
    assert (free[j].max() - free[j].min()) < 0.03
    assert (fixed[j].max() - fixed[j].min()) > 0.3


def test_reference_consistent_with_phase13(stack):
    _, _, fit = stack
    ag, d0, _ = fit_stats(fit)
    assert 0.008 <= ag <= 0.028
    assert 3.0 < d0 < 14.0


def test_no_single_tracer_owns_the_signal(stack):
    """Dropping LRG1 (a supporter's complement) or Lya (the strongest
    opponent) must leave the preference alive (> 4), and dropping Lya
    must INCREASE it (Lya pulls toward LCDM) — characterization of the
    measured ownership structure."""
    bao, _, fit = stack
    _, d0, _ = fit_stats(fit)
    fit.bao = drop_bao(bao, TRACER_BLOCKS["Lya z2.33"])
    _, d_lya, _ = fit_stats(fit)
    fit.bao = drop_bao(bao, TRACER_BLOCKS["LRG1 z0.51"])
    _, d_lrg1, _ = fit_stats(fit)
    fit.bao = bao
    assert d_lya > d0
    assert min(d_lya, d_lrg1) > 4.0
