"""Phase 14: who owns the dynamical-dark-energy preference?

Phase 13's full ladder prefers a late-time glide alpha_g = +0.018 over
LCDM by dchi2 = 7.5 (2.7 sigma with SH0ES; 3.4 without).  Before that
number is trusted as physics it must survive ownership audits:

  (a) data-sector ablation -- refit with whole sectors removed
      (no SN / no BAO / no SH0ES / no CMB) to locate which combinations
      carry the preference;
  (b) BAO tracer jackknife -- drop each of the 7 DESI DR2 tracers;
  (c) SN survey jackknife -- drop each Pantheon+ IDSURVEY (with the
      full covariance submatrix, as in Phase 2b).

A preference owned by one tracer or one survey is a systematics
candidate; one spread across independent data is a physics candidate.
All fits reuse the Phase 13 AnchorFit machinery (tables built once);
the jackknife grid is coarser than Phase 13's headline grid (stated),
so the all-data reference is recomputed on the same grid -- shifts are
measured apples-to-apples.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_io import load_cut_sample  # noqa: E402
from phase12 import SnProfiler, load_bao  # noqa: E402
from phase13 import AnchorFit  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM_GRID = np.linspace(0.28, 0.34, 13)
AG_GRID = np.linspace(0.0, 0.032, 17)

TRACER_BLOCKS = {           # row indices in the DESI DR2 mean vector
    "BGS z0.30": [0], "LRG1 z0.51": [1, 2], "LRG2 z0.71": [3, 4],
    "LRG3+ELG1 z0.93": [5, 6], "ELG2 z1.32": [7, 8],
    "QSO z1.48": [9, 10], "Lya z2.33": [11, 12]}


class NullSN:
    """SN sector removed: zero chi2, zero alpha_p."""

    def profile(self, om, ags):
        n = len(np.atleast_1d(ags))
        return np.zeros(n), np.zeros(n), np.zeros(n)


def drop_bao(bao, rows):
    z, d, kind, cov = bao
    keep = np.setdiff1d(np.arange(len(z)), rows)
    return z[keep], d[keep], kind[keep], cov[np.ix_(keep, keep)]


def fit_stats(fit, use_cmb=True, use_shoes=True, use_bbn=True):
    """(alpha_g_hat, dchi2 at alpha_g = 0, chi2_min) on the audit grid."""
    r = fit.chi2_grid(OM_GRID, AG_GRID, use_cmb=use_cmb,
                      use_shoes=use_shoes, use_bbn=use_bbn)
    prof = r["chi2"].min(axis=0)
    j = int(np.argmin(prof))
    return AG_GRID[j], prof[0] - prof[j], float(prof[j])


def main():
    FIG_DIR.mkdir(exist_ok=True)
    bao = load_bao()
    df, cov = load_cut_sample()
    snp = SnProfiler(df, cov)
    fit = AnchorFit(bao, snp)

    print("=== reference (all data, audit grid) ===")
    ag0, d0, c0 = fit_stats(fit)
    print(f"  alpha_g = {ag0:+.4f}, dchi2(0) = {d0:.2f}")

    print("=== (a) sector ablation ===")
    rows_a = []
    for name, kw in (("no SH0ES", {"use_shoes": False}),
                     ("no CMB", {"use_cmb": False}),
                     ("no BBN", {"use_bbn": False})):
        ag, d, _ = fit_stats(fit, **kw)
        rows_a.append((name, ag, d))
        print(f"  {name:10s}: alpha_g = {ag:+.4f}, dchi2(0) = {d:.2f}")
    fit.snp = NullSN()
    ag, d, _ = fit_stats(fit)
    rows_a.append(("no SN", ag, d))
    print(f"  {'no SN':10s}: alpha_g = {ag:+.4f}, dchi2(0) = {d:.2f}")
    fit.snp = snp

    print("=== (b) BAO tracer jackknife ===")
    rows_b = []
    for name, idx in TRACER_BLOCKS.items():
        fit.bao = drop_bao(bao, idx)
        ag, d, _ = fit_stats(fit)
        rows_b.append((name, ag, d))
        print(f"  drop {name:16s}: alpha_g = {ag:+.4f}, "
              f"dchi2(0) = {d:.2f}  (shift {d - d0:+.2f})")
    fit.bao = bao

    print("=== (c) SN survey jackknife ===")
    rows_c = []
    ids = df["IDSURVEY"].to_numpy()
    for sid in sorted(np.unique(ids)):
        sel = np.flatnonzero(ids != sid)
        n_drop = int((ids == sid).sum())
        sub = df.iloc[sel].reset_index(drop=True)
        fit.snp = SnProfiler(sub, cov[np.ix_(sel, sel)])
        ag, d, _ = fit_stats(fit)
        rows_c.append((f"IDSURVEY {sid}", n_drop, ag, d))
        flag = "  <-- flagged" if abs(d - d0) > 0.5 * d0 else ""
        print(f"  drop IDSURVEY {sid:3d} (n={n_drop:4d}): "
              f"alpha_g = {ag:+.4f}, dchi2(0) = {d:.2f}{flag}")
    fit.snp = snp

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax = axes[0]
    names = [r[0] for r in rows_b]
    vals = [r[2] for r in rows_b]
    ax.barh(range(len(names)), vals, color="#1a6fb5", alpha=0.8)
    ax.axvline(d0, color="k", lw=1.4, label=f"all data ({d0:.1f})")
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel(r"$\Delta\chi^2(\alpha_g{=}0)$ after dropping tracer")
    ax.set_title("BAO tracer jackknife")
    ax.legend(fontsize=8)
    ax = axes[1]
    dsn = [r[3] for r in rows_c]
    nsn = [r[1] for r in rows_c]
    ax.scatter(nsn, dsn, s=22, color="#c2452f")
    for r in rows_c:
        if abs(r[3] - d0) > 0.5 * d0:
            ax.annotate(r[0], (r[1], r[3]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.axhline(d0, color="k", lw=1.4, label=f"all data ({d0:.1f})")
    ax.set_xscale("log")
    ax.set_xlabel("supernovae dropped")
    ax.set_ylabel(r"$\Delta\chi^2(\alpha_g{=}0)$ after drop")
    ax.set_title("Pantheon+ survey jackknife")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "signal_ownership.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'signal_ownership.png'}")

    lines = ["unit,n_dropped,alpha_g,dchi2_0"]
    lines += [f"{n},-,{a:+.4f},{d:.3f}" for n, a, d in rows_a]
    lines += [f"drop {n},-,{a:+.4f},{d:.3f}" for n, a, d in rows_b]
    lines += [f"drop {n},{k},{a:+.4f},{d:.3f}" for n, k, a, d in rows_c]
    (FIG_DIR / "signal_ownership.csv").write_text("\n".join(lines))
    print(f"wrote {FIG_DIR / 'signal_ownership.csv'}")


if __name__ == "__main__":
    main()
