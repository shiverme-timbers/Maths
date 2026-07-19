"""Phase 1: reproduce the verified GLS results on Pantheon+SH0ES.

Run as a script to print the fit summary, write the cumulative-bin table
(figures/h0_vs_zmax.csv) and the drift figure (figures/h0_drift.png).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cosmology import fit_glide, fit_h0_offset, mu_model  # noqa: E402
from data_io import load_cut_sample  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# Cumulative z_max ladder: spans the sample from the low-z anchor to the
# full range, roughly even in log(1+z) coverage of the catalog.
ZMAX_LADDER = [0.05, 0.07, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.20, 2.30]


def diag_only_fit(df, cov, omega_m=0.334):
    """Sanity variant: diagonal errors only (no off-diagonal covariance)."""
    return fit_h0_offset(df, np.diag(np.diag(cov)), omega_m=omega_m)


def cumulative_bin_table(df, cov, omega_m=0.334):
    """Constant-H0 fit restricted to zHD <= z_max for each ladder rung."""
    rows = []
    z = df["zHD"].to_numpy()
    for zmax in ZMAX_LADDER:
        sel = np.flatnonzero(z <= zmax)
        sub = df.iloc[sel].reset_index(drop=True)
        subcov = cov[np.ix_(sel, sel)]
        fit = fit_h0_offset(sub, subcov, omega_m=omega_m)
        rows.append({"z_max": zmax, "n_sne": len(sel), "H0": fit["H0"],
                     "sigma_H0": fit["sigma_H0"], "chi2_dof": fit["chi2_dof"]})
    return pd.DataFrame(rows)


def drift_figure(table, glide, out_path):
    """H0(<z_max) with the fitted glide overlaid, plus Planck for context."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.errorbar(table["z_max"], table["H0"], yerr=table["sigma_H0"],
                fmt="o", ms=4.5, capsize=3, color="#1a6fb5",
                label=r"cumulative GLS fit, $z_\mathrm{HD} \leq z_\mathrm{max}$")
    zg = np.geomspace(0.02, 2.4, 200)
    h0, a = glide["H0"], glide["alpha"]
    ax.plot(zg, h0 * (1 + zg) ** (-a), "-", color="#c2452f",
            label=rf"fitted glide: $\alpha = {a:+.4f} \pm {glide['sigma_alpha']:.4f}$")
    ax.plot(zg, h0 * (1 + zg) ** (-0.0122), "--", color="#c2452f", alpha=0.6,
            label=r"reconciling glide $\alpha = 0.0122$ (73.4$\to$67.4 by $z{=}1100$)")
    ax.axhline(67.4, color="0.4", ls=":", label=r"Planck $H_0 = 67.4$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$z_\mathrm{max}$")
    ax.set_ylabel(r"$H_0$ [km s$^{-1}$ Mpc$^{-1}$]")
    ax.set_title("Pantheon+SH0ES: does the fitted $H_0$ drift with survey depth?")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    df, cov = load_cut_sample()
    full = fit_h0_offset(df, cov)
    glide = fit_glide(df, cov)
    diag = diag_only_fit(df, cov)
    print(f"full GLS:  H0 = {full['H0']:.3f} +/- {full['sigma_H0']:.3f}, "
          f"chi2/dof = {full['chi2_dof']:.4f}")
    print(f"glide:     H0 = {glide['H0']:.3f} +/- {glide['sigma_H0']:.3f}, "
          f"alpha = {glide['alpha']:+.4f} +/- {glide['sigma_alpha']:.4f}, "
          f"corr = {glide['corr_H0_alpha']:+.3f}, chi2/dof = {glide['chi2_dof']:.4f}")
    print(f"diag-only: H0 = {diag['H0']:.3f} +/- {diag['sigma_H0']:.3f}")

    FIG_DIR.mkdir(exist_ok=True)
    table = cumulative_bin_table(df, cov)
    table.to_csv(FIG_DIR / "h0_vs_zmax.csv", index=False, float_format="%.4f")
    print(table.to_string(index=False))
    drift_figure(table, glide, FIG_DIR / "h0_drift.png")
    print(f"wrote {FIG_DIR / 'h0_vs_zmax.csv'} and {FIG_DIR / 'h0_drift.png'}")


if __name__ == "__main__":
    main()
