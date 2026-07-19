"""Phase 5: paying the debts of Phases 2 and 4.

a) 3+1 mode-summed particle pumping from the dS->AdS->dS sweep, with the
   closed-form continuum limit n = v^{3/2}/(8 pi^3) per fermion dof
   (single crossing) and its Stueckelberg-averaged double-crossing
   analog, verified against the exact mode-by-mode evolution.
b) Correlated-calibration Fisher: what a shared calibration offset among
   the high-z anchors does to the Phase 2d forecast.  Punchline: with
   internal redshift spread there is no hard floor, only an N penalty;
   single-redshift anchor populations DO floor at sigma_cal / lever.
c) Optimal design for the glide race: where to put the anchors.  The
   c-optimal design flips when the calibration nuisance is turned on.
   Plus the empirical alpha-information density of Pantheon+ itself.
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
from cosmology import mu_model  # noqa: E402
from data_io import load_cut_sample  # noqa: E402
from phase4_curved_ledger import M_double, M_tanh, evolve  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

SIGMA_ALPHA_TARGET = 0.004


# ------------------------------------------------------- a) 3+1 mode sum
def pumped_density_single(m0=50.0, tau=25.0, k_max=3.0, n_k=80,
                          t_max=150.0, n_steps=200_000):
    """Mode-summed pumped number density for one crossing, vs closed form.

    Continuum 3+1: n = int k^2 dk/(2 pi^2) P(k) per fermion dof; with
    P = exp(-pi k^2 / v) this integrates to n = v^{3/2} / (8 pi^3).
    """
    v = m0 / tau
    ks = np.linspace(0.02, k_max, n_k)
    M = M_tanh(m0, tau)
    p = evolve(ks, lambda eta: M(eta), (-t_max, t_max), n_steps)
    n_numeric = np.trapezoid(ks ** 2 * p, ks) / (2 * np.pi ** 2)
    n_closed = v ** 1.5 / (8 * np.pi ** 3)
    return n_numeric, n_closed, ks, p


def pumped_density_double(m0=50.0, tau=25.0, k_max=3.0, n_k=80,
                          t_max=200.0, n_steps=300_000):
    """Same for the full dS->AdS->dS sweep (two interfering crossings).

    Phase-averaging the Stueckelberg factor sin^2(phi) -> 1/2 gives
    <P_2> = 2P(1-P), whose mode integral is the closed form
    n = (v^{3/2}/(4 pi^3)) (1 - 2^{-3/2}).  The exact mode sum oscillates
    around this; the comparison quantifies how much survives interference.
    """
    v = np.sqrt(2.0) * m0 / tau          # local rate at the sech^2 crossings
    ks = np.linspace(0.02, k_max, n_k)
    M = M_double(m0, tau)
    p2 = evolve(ks, lambda eta: M(eta), (-t_max, t_max), n_steps)
    n_numeric = np.trapezoid(ks ** 2 * p2, ks) / (2 * np.pi ** 2)
    n_avg = (v ** 1.5 / (4 * np.pi ** 3)) * (1 - 2 ** -1.5)
    return n_numeric, n_avg, ks, p2


def backreaction_ratio(m0=50.0, tau=25.0):
    """Pumped energy density vs the condensate kinetic energy at crossing.

    Schematic but dimensionally honest: rho_pumped ~ m0 * n (late-time
    quanta are non-relativistic, E ~ m_eff -> m0), rho_drive ~ v^2/2
    (unit-normalized condensate kinetic term M'(eta_c)^2/2).  Ratio
    = m0 v^{3/2} / (4 pi^3 v^2) = m0 / (4 pi^3 sqrt(v) tau ... ) --
    computed numerically from the measured n, not the formula.
    """
    n_num, _, _, _ = pumped_density_single(m0, tau)
    rho_pumped = m0 * n_num
    rho_drive = 0.5 * (m0 / tau) ** 2
    return rho_pumped / rho_drive


# ------------------------------------- b) correlated-calibration Fisher
def _existing_fisher(df, cov):
    z = df["zHD"].to_numpy()
    X = np.column_stack([-np.ones_like(z), 5 * np.log10(1 + z)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    return Xw.T @ Xw


def _anchor_moments(z_lo=3.0, z_hi=10.0, n_grid=256):
    """Population moments of the anchor design row x = (-1, g, 1),
    g = 5 log10(1+z), z uniform in log(1+z) over [z_lo, z_hi]."""
    g = 5 * np.log10(np.geomspace(1 + z_lo, 1 + z_hi, n_grid))
    x = np.column_stack([-np.ones_like(g), g, np.ones_like(g)])
    return (x[:, :, None] * x[:, None, :]).mean(axis=0)


def sigma_alpha_with_calibration(F0, n, sigma_mu, sigma_cal,
                                 moments=None):
    """Marginalized sigma_alpha with a shared anchor offset c ~ N(0, s_cal).

    Parameters (b1, alpha, c); c multiplies 1 only for new anchors, and
    carries the prior 1/sigma_cal^2.  sigma_cal = 0 recovers Phase 2d.
    """
    if moments is None:
        moments = _anchor_moments()
    F = np.zeros((3, 3))
    F[:2, :2] = F0
    F += (n / sigma_mu ** 2) * moments
    if sigma_cal > 0:
        F[2, 2] += 1.0 / sigma_cal ** 2
    else:  # perfect calibration: drop the nuisance entirely
        F = F0 + (n / sigma_mu ** 2) * moments[:2, :2]
        return np.sqrt(np.linalg.inv(F)[1, 1])
    return np.sqrt(np.linalg.inv(F)[1, 1])


def calibration_table(F0, sigma_mu=0.10,
                      sigma_cals=(0.0, 0.005, 0.01, 0.02, 0.05),
                      n_max=1_000_000):
    """N needed for sigma_alpha = 0.004 vs the calibration prior width."""
    rows = []
    for s_cal in sigma_cals:
        def sa(n):
            return sigma_alpha_with_calibration(F0, n, sigma_mu, s_cal)
        floor = sa(10 ** 9)
        if sa(n_max) > SIGMA_ALPHA_TARGET:
            rows.append({"sigma_cal": s_cal, "n_needed": np.nan,
                         "sigma_alpha_floor": floor})
            continue
        lo, hi = 0, n_max
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if sa(mid) > SIGMA_ALPHA_TARGET else (lo, mid)
        rows.append({"sigma_cal": s_cal, "n_needed": hi,
                     "sigma_alpha_floor": floor})
    return pd.DataFrame(rows)


def single_z_floor(F0, z_star, sigma_cal):
    """All anchors at one redshift: sigma_alpha floors as N -> infinity.

    With zero internal spread, alpha rides entirely on the anchor-vs-SN
    lever, and the shared offset c is degenerate with that comparison up
    to its prior: the floor is analytically sigma_cal-limited.
    """
    g = 5 * np.log10(1 + z_star)
    x = np.array([-1.0, g, 1.0])
    F = np.zeros((3, 3))
    F[:2, :2] = F0
    F += 1e12 * np.outer(x, x)          # N/sigma^2 -> infinity
    F[2, 2] += 1.0 / sigma_cal ** 2
    return np.sqrt(np.linalg.inv(F)[1, 1])


# ------------------------------------------------- c) optimal design
def placement_curve(F0, n=45, sigma_mu=0.10, sigma_cal=0.0,
                    z_grid=None):
    """sigma_alpha when ALL n anchors sit at a single redshift z*."""
    if z_grid is None:
        z_grid = np.linspace(3, 10, 36)
    out = []
    for z in z_grid:
        g = 5 * np.log10(1 + z)
        x = np.array([-1.0, g, 1.0])
        mom = np.outer(x, x)
        out.append(sigma_alpha_with_calibration(F0, n, sigma_mu, sigma_cal,
                                                moments=mom))
    return z_grid, np.array(out)


def two_point_design(F0, n=45, sigma_mu=0.10, sigma_cal=0.02,
                     z_pair=(3.0, 10.0)):
    """Half the anchors at each end of the range, with the nuisance on."""
    g = 5 * np.log10(1 + np.asarray(z_pair))
    x = np.column_stack([-np.ones(2), g, np.ones(2)])
    mom = (x[:, :, None] * x[:, None, :]).mean(axis=0)
    return sigma_alpha_with_calibration(F0, n, sigma_mu, sigma_cal,
                                        moments=mom)


def alpha_information_density(df, cov, zmaxes=(0.05, 0.1, 0.15, 0.2, 0.3,
                                               0.5, 0.8, 1.2, 2.3)):
    """Cumulative profiled Fisher information for alpha in Pantheon+ itself:
    I(z_max) = 1/sigma_alpha^2 using SNe with zHD <= z_max, full cov."""
    z = df["zHD"].to_numpy()
    rows = []
    for zm in zmaxes:
        sel = np.flatnonzero(z <= zm)
        if len(sel) < 10:
            continue
        sub = df.iloc[sel]
        F = _existing_fisher(sub, cov[np.ix_(sel, sel)])
        rows.append({"z_max": zm, "n_sne": len(sel),
                     "info_alpha": F[1, 1] - F[0, 1] ** 2 / F[0, 0]})
    out = pd.DataFrame(rows)
    out["info_frac"] = out["info_alpha"] / out["info_alpha"].iloc[-1]
    return out


def main():
    FIG_DIR.mkdir(exist_ok=True)

    print("=== (a) 3+1 mode-summed pumping ===")
    n1, c1, ks, p1 = pumped_density_single()
    print(f"  single crossing: mode sum {n1:.6e}  closed form {c1:.6e}  "
          f"ratio {n1 / c1:.4f}")
    n2, c2, _, p2 = pumped_density_double()
    print(f"  double crossing: mode sum {n2:.6e}  phase-avg form {c2:.6e}  "
          f"ratio {n2 / c2:.4f}")
    br = backreaction_ratio()
    print(f"  backreaction ratio rho_pumped/rho_drive = {br:.4e}")

    df, cov = load_cut_sample()
    F0 = _existing_fisher(df, cov)

    print("=== (b) correlated calibration ===")
    tab = calibration_table(F0)
    tab.to_csv(FIG_DIR / "calibration_fisher.csv", index=False)
    print(tab.to_string(index=False))
    for s_cal in (0.01, 0.02, 0.05):
        fl = single_z_floor(F0, 10.0, s_cal)
        print(f"  single-z (z=10) floor at sigma_cal={s_cal}: "
              f"sigma_alpha >= {fl:.5f}")

    print("=== (c) optimal design ===")
    zg, curve_free = placement_curve(F0, sigma_cal=0.0)
    _, curve_cal = placement_curve(F0, sigma_cal=0.02)
    two_pt = two_point_design(F0)
    print(f"  no nuisance: best single-z placement z*={zg[np.argmin(curve_free)]:.1f} "
          f"(sigma_alpha {curve_free.min():.5f}); z*=3 gives {curve_free[0]:.5f}")
    print(f"  sigma_cal=0.02: best single-z {curve_cal.min():.5f} at "
          f"z*={zg[np.argmin(curve_cal)]:.1f}; two-point (3,10) {two_pt:.5f}")
    info = alpha_information_density(df, cov)
    info.to_csv(FIG_DIR / "alpha_information.csv", index=False,
                float_format="%.5f")
    print(info.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    ax.plot(ks, p1, color="#1a6fb5", label="single crossing")
    ax.plot(ks, p2, color="#c2452f", lw=0.8, label="double (interfering)")
    ax.plot(ks, np.exp(-np.pi * ks ** 2 / 2.0), "k--", lw=1, label=r"$e^{-\pi k^2/v}$")
    ax.set_xlabel("$k$"); ax.set_ylabel("transfer $P(k)$")
    ax.set_title("3+1 mode spectrum of the sweep"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(zg, curve_free, color="#1a6fb5", label=r"$\sigma_{cal}=0$")
    ax.plot(zg, curve_cal, color="#c2452f", label=r"$\sigma_{cal}=0.02$")
    ax.axhline(two_pt, color="#c2452f", ls=":",
               label="two-point (3,10), $\\sigma_{cal}=0.02$")
    ax.axhline(SIGMA_ALPHA_TARGET, color="k", ls="--", lw=1)
    ax.set_xlabel("single placement redshift $z_*$")
    ax.set_ylabel(r"$\sigma_\alpha$ (45 anchors, $\sigma_\mu=0.1$)")
    ax.set_title("the optimal design flips"); ax.legend(fontsize=7)
    ax = axes[2]
    ax.semilogx(info["z_max"], info["info_frac"], "o-", color="#1a6fb5")
    ax.set_xlabel(r"$z_\mathrm{max}$")
    ax.set_ylabel(r"fraction of total $\alpha$-information")
    ax.set_title("where Pantheon+ knows about the glide")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase5_design.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'phase5_design.png'} and CSVs")


if __name__ == "__main__":
    main()
