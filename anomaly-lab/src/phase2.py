"""Phase 2: extend the glide-vs-offset race.

a) profile Omega_m and a joint (H0, Omega_m, alpha) fit
b) jackknife by IDSURVEY
c) full-covariance residual dipole on the sky
d) Fisher forecast for high-z standard candles/sirens

Run as a script: prints all tables, writes figures/ and CSVs.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cosmology import H0_REF, fit_glide, gls, mu_model  # noqa: E402
from data_io import load_cut_sample  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

SIGMA_ALPHA_FULL = 0.0153      # Phase 1 full-sample sigma_alpha (jackknife unit)
SIGMA_ALPHA_TARGET = 0.004     # separates rigid offset from reconciling glide


# ---------------------------------------------------------------- a) Omega_m
def profile_omega_m(df, cov, om_grid=None):
    """Refit the (H0, alpha) glide on a grid of fixed Omega_m values.

    The covariance (hence its Cholesky factor) and the design matrix do not
    depend on Omega_m, so we factor once and re-whiten only the residual.
    """
    if om_grid is None:
        om_grid = np.linspace(0.28, 0.40, 121)
    z_hd = df["zHD"].to_numpy()
    z_hel = df["zHEL"].to_numpy()
    mu_obs = df["MU_SH0ES"].to_numpy()
    X = np.column_stack([-np.ones_like(z_hd), 5.0 * np.log10(1.0 + z_hd)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    pcov = np.linalg.inv(Xw.T @ Xw)
    rows = []
    for om in om_grid:
        r = mu_obs - mu_model(z_hd, z_hel, om)
        rw = solve_triangular(L, r, lower=True)
        beta = pcov @ (Xw.T @ rw)
        chi2 = float((rw - Xw @ beta) @ (rw - Xw @ beta))
        rows.append({"omega_m": om, "H0": H0_REF * 10 ** (beta[0] / 5),
                     "alpha": beta[1], "chi2": chi2})
    out = pd.DataFrame(rows)
    out["sigma_alpha"] = np.sqrt(pcov[1, 1])   # Omega_m-independent
    out["sigma_H0"] = out["H0"] * np.log(10) / 5 * np.sqrt(pcov[0, 0])
    return out


def joint_h0_om_alpha(profile):
    """Profile-likelihood joint (H0, Omega_m, alpha) fit over the grid.

    Omega_m is the only nonlinear parameter, so the exact joint fit is the
    minimum of the profiled chi2(Omega_m).  In practice the profile is
    nearly FLAT (Delta-chi2 < 1 across [0.28, 0.40]): Omega_m is
    unconstrained by this fit and alpha rides the degeneracy.  We report
    the flatness and the degeneracy slopes rather than a sham minimum.
    """
    i = int(profile["chi2"].idxmin())
    row = profile.iloc[i]
    chi2_span = float(profile["chi2"].max() - profile["chi2"].min())
    at_edge = i in (0, len(profile) - 1)
    # degeneracy directions (the profile is linear to high accuracy)
    dalpha_dom = np.polyfit(profile["omega_m"], profile["alpha"], 1)[0]
    dh0_dom = np.polyfit(profile["omega_m"], profile["H0"], 1)[0]
    # Omega_m value where alpha(Omega_m) equals the reconciling glide,
    # and the +/- 1 sigma window around it
    a0, a1 = np.polyfit(profile["omega_m"], profile["alpha"], 1)[::-1]
    om_reconcile = (0.0122 - a0) / a1
    om_window = row["sigma_alpha"] / abs(a1)
    return {"omega_m_at_min": row["omega_m"], "min_at_grid_edge": at_edge,
            "chi2_span_over_grid": chi2_span,
            "omega_m_constrained": chi2_span > 1.0,
            "H0": row["H0"], "alpha": row["alpha"],
            "sigma_alpha_fixed_om": row["sigma_alpha"],
            "dalpha_dom": dalpha_dom, "dh0_dom": dh0_dom,
            "om_where_glide_reconciles": om_reconcile,
            "om_reconcile_1sigma_halfwidth": om_window,
            "chi2_min": float(row["chi2"])}


# ---------------------------------------------------------------- b) jackknife
def jackknife_by_survey(df, cov):
    """Drop one IDSURVEY at a time and refit the (H0, alpha) glide."""
    rows = []
    ids = df["IDSURVEY"].to_numpy()
    for sid in np.unique(ids):
        keep = np.flatnonzero(ids != sid)
        sub = df.iloc[keep].reset_index(drop=True)
        fit = fit_glide(sub, cov[np.ix_(keep, keep)])
        rows.append({"idsurvey": int(sid), "n_dropped": int((ids == sid).sum()),
                     "alpha": fit["alpha"], "sigma_alpha": fit["sigma_alpha"],
                     "H0": fit["H0"]})
    out = pd.DataFrame(rows)
    out["dalpha_over_sigma"] = (out["alpha"] - 0.00528) / SIGMA_ALPHA_FULL
    out["flag"] = np.abs(out["dalpha_over_sigma"]) > 0.5
    return out.sort_values("dalpha_over_sigma", key=np.abs, ascending=False)


# ---------------------------------------------------------------- c) sky dipole
def unit_vectors(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra),
                            np.cos(dec) * np.sin(ra),
                            np.sin(dec)])


def sky_dipole(df, cov, omega_m=0.334):
    """Monopole + glide + dipole GLS fit to the Hubble residuals.

    Design [1, 5log10(1+z), nx, ny, nz]: the dipole is measured with the
    monopole (H0) and glide marginalized, full covariance throughout.
    """
    z_hd = df["zHD"].to_numpy()
    r = df["MU_SH0ES"].to_numpy() - mu_model(z_hd, df["zHEL"].to_numpy(), omega_m)
    n = unit_vectors(df["RA"].to_numpy(), df["DEC"].to_numpy())
    X = np.column_stack([np.ones_like(z_hd), 5 * np.log10(1 + z_hd), n])
    beta, pcov, chi2 = gls(X, r, cov)
    d = beta[2:]
    dcov = pcov[2:, 2:]
    amp = np.linalg.norm(d)
    u = d / amp
    sigma_amp = float(np.sqrt(u @ dcov @ u))
    ra = np.degrees(np.arctan2(d[1], d[0])) % 360
    dec = np.degrees(np.arcsin(d[2] / amp))
    # direction errors by linearization (Jacobians of ra, dec wrt d)
    dx, dy, dz = d
    rho2 = dx**2 + dy**2
    J_ra = np.array([-dy / rho2, dx / rho2, 0.0])
    J_dec = np.array([-dx * dz, -dy * dz, rho2]) / (amp**2 * np.sqrt(rho2))
    sigma_ra = np.degrees(np.sqrt(J_ra @ dcov @ J_ra))
    sigma_dec = np.degrees(np.sqrt(J_dec @ dcov @ J_dec))
    # significance: Delta-chi2 against the no-dipole (monopole+glide) model
    _, _, chi2_nodip = gls(X[:, :2], r, cov)
    return {"dipole_mag": amp, "sigma_amp": sigma_amp,
            "ra_deg": ra, "sigma_ra_deg": sigma_ra,
            "dec_deg": dec, "sigma_dec_deg": sigma_dec,
            "delta_chi2_3dof": chi2_nodip - chi2, "d_vec": d, "d_cov": dcov}


# ---------------------------------------------------------------- d) forecast
def fisher_forecast(df, cov, sigma_mus=(0.05, 0.10, 0.15, 0.20, 0.30),
                    n_max=100_000):
    """How many independent z=3-10 distance anchors reach sigma_alpha=0.004?

    Existing sample: whitened Fisher of the (offset, alpha) design. New
    objects: N placed uniform in log(1+z) over [3, 10], independent errors
    sigma_mu each, sharing the offset parameter (see caveat in RESULTS.md).
    """
    z_hd = df["zHD"].to_numpy()
    X = np.column_stack([-np.ones_like(z_hd), 5 * np.log10(1 + z_hd)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    F0 = Xw.T @ Xw
    # per-object design moments for the new population
    zs = np.expm1(np.linspace(np.log(4.0), np.log(11.0), 64))  # 1+z in [4,11]
    g = 5 * np.log10(1 + zs)
    m = np.array([[1.0, -g.mean()], [-g.mean(), (g**2).mean()]])
    rows = []
    for sig in sigma_mus:
        # sigma_alpha(N) is monotone decreasing; bisect for the target
        def sigma_alpha(n):
            F = F0 + (n / sig**2) * m
            return np.sqrt(np.linalg.inv(F)[1, 1])
        if sigma_alpha(n_max) > SIGMA_ALPHA_TARGET:
            rows.append({"sigma_mu": sig, "n_needed": np.nan,
                         "sigma_alpha_at_nmax": sigma_alpha(n_max)})
            continue
        lo, hi = 0, n_max
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if sigma_alpha(mid) > SIGMA_ALPHA_TARGET else (lo, mid)
        rows.append({"sigma_mu": sig, "n_needed": hi,
                     "sigma_alpha_at_nmax": sigma_alpha(hi)})
    return pd.DataFrame(rows), F0, m


def forecast_figure(df, cov, out_path):
    """sigma_alpha vs N curves for several per-object sigma_mu."""
    _, F0, m = fisher_forecast(df, cov)
    ns = np.unique(np.geomspace(1, 3000, 200).astype(int))
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for sig in (0.05, 0.10, 0.15, 0.20, 0.30):
        sa = [np.sqrt(np.linalg.inv(F0 + (n / sig**2) * m)[1, 1]) for n in ns]
        ax.loglog(ns, sa, label=rf"$\sigma_\mu = {sig:.2f}$ mag")
    ax.axhline(SIGMA_ALPHA_TARGET, color="k", ls="--", lw=1,
               label=r"target $\sigma_\alpha = 0.004$")
    ax.set_xlabel("number of $z=3$–$10$ distance anchors")
    ax.set_ylabel(r"marginalized $\sigma_\alpha$")
    ax.set_title("Fisher forecast: resolving glide vs rigid offset")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    df, cov = load_cut_sample()
    FIG_DIR.mkdir(exist_ok=True)

    print("=== (a) Omega_m profile ===")
    prof = profile_omega_m(df, cov)
    prof.to_csv(FIG_DIR / "omegam_profile.csv", index=False, float_format="%.6f")
    joint = joint_h0_om_alpha(prof)
    for k, v in joint.items():
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
    edge = prof.iloc[[0, len(prof) // 2, -1]]
    print(edge.to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
    ax[0].plot(prof["omega_m"], prof["alpha"], color="#1a6fb5")
    ax[0].fill_between(prof["omega_m"], prof["alpha"] - prof["sigma_alpha"],
                       prof["alpha"] + prof["sigma_alpha"], alpha=0.2)
    ax[0].axhline(0.0122, ls="--", color="#c2452f", label=r"reconciling $\alpha$")
    ax[0].axhline(0, ls=":", color="0.4")
    ax[0].set_xlabel(r"$\Omega_m$ (fixed)"); ax[0].set_ylabel(r"$\alpha$")
    ax[0].legend(fontsize=8)
    ax[1].plot(prof["omega_m"], prof["chi2"] - joint["chi2_min"], color="#1a6fb5")
    ax[1].axhline(1, ls=":", color="0.4")
    ax[1].set_xlabel(r"$\Omega_m$"); ax[1].set_ylabel(r"$\Delta\chi^2$")
    fig.tight_layout(); fig.savefig(FIG_DIR / "omegam_profile.png", dpi=160)
    plt.close(fig)

    print("\n=== (b) jackknife by IDSURVEY ===")
    jk = jackknife_by_survey(df, cov)
    jk.to_csv(FIG_DIR / "jackknife_alpha.csv", index=False, float_format="%.6f")
    print(jk.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.bar(jk["idsurvey"].astype(str), jk["dalpha_over_sigma"],
           color=np.where(jk["flag"], "#c2452f", "#1a6fb5"))
    ax.axhline(0.5, ls="--", color="0.5"); ax.axhline(-0.5, ls="--", color="0.5")
    ax.set_xlabel("IDSURVEY dropped"); ax.set_ylabel(r"$\Delta\alpha / \sigma_\alpha$")
    ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "jackknife_alpha.png", dpi=160)
    plt.close(fig)

    print("\n=== (c) sky dipole ===")
    dip = sky_dipole(df, cov)
    for k in ("dipole_mag", "sigma_amp", "ra_deg", "sigma_ra_deg",
              "dec_deg", "sigma_dec_deg", "delta_chi2_3dof"):
        print(f"  {k}: {dip[k]:.4f}")

    print("\n=== (d) Fisher forecast ===")
    fc, _, _ = fisher_forecast(df, cov)
    fc.to_csv(FIG_DIR / "fisher_forecast.csv", index=False)
    print(fc.to_string(index=False))
    forecast_figure(df, cov, FIG_DIR / "fisher_forecast.png")
    # glide predictions the forecast would test
    for z in (4, 10):
        print(f"  reconciling glide predicts H0-inference at z={z}: "
              f"{73.423 * (1 + z) ** -0.0122:.2f}")


if __name__ == "__main__":
    main()
