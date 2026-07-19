"""Phase 6: where the winds blow.

a) The coupled sweep: the condensate M(eta) now FEELS the fermions it
   excites.  Mean-field system per mode k (3+1 measure k^2 dk / 2 pi^2):

       i psi_k' = (k sigma_x + M sigma_z) psi_k
       M''      = -g * sum_k w_k ( <sigma_z>_k + M/omega_k )

   The subtraction M/omega_k is normal-ordering against the instantaneous
   adiabatic vacuum (Feynman-Hellmann: <sigma_z>_vac = -M/omega), which
   renders the source UV-finite.  Exactly conserved (derived, then used
   as the integration audit):

       E = M'^2/2 + g * sum_k w_k ( <H_k> + omega_k ).

   Prediction derived before running: past the crossing the excited modes
   exert a nearly constant drag force 2 g n (n = pumped density), so the
   condensate travels M_max ~ v_c^2 / (4 g n) before turning around --
   and then oscillates, trapped at the massless point.

b) Directional glide: does alpha depend on sky direction?  Design
   [-1, gamma, gamma*nx, gamma*ny, gamma*nz], gamma = 5 log10(1+z), full
   covariance.

c) Pipeline closure: Everpresent-Lambda realizations (Phase 3) pushed
   through the Phase 1 glide fitter -- the alpha distribution the model
   PREDICTS for Pantheon+, vs the measured 0.0053 +/- 0.0153.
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
from cosmology import gls, mu_model  # noqa: E402
from data_io import load_cut_sample  # noqa: E402
from phase2 import unit_vectors  # noqa: E402
from phase3 import OM0, run_realizations  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

ALPHA_MEAS, SIGMA_ALPHA_MEAS = 0.00528, 0.01535   # Phase 1 measurement


# ------------------------------------------------------ a) coupled sweep
def coupled_sweep(g, m_init=-20.0, v0=2.0, k_max=3.0, n_k=80,
                  t_end=60.0, h=0.002):
    """Evolve the fermion-condensate system; return trajectory + audit.

    Free condensate (no potential): without coupling M(eta) is exactly
    the linear Landau-Zener sweep M = m_init + v0*eta.
    """
    ks = np.linspace(0.02, k_max, n_k)
    dk = ks[1] - ks[0]
    w = ks ** 2 * dk / (2 * np.pi ** 2)          # 3+1 measure per dof

    def ground(m):
        e = np.hypot(ks, m)
        v = np.column_stack([ks, -(m + e)]).astype(complex)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def sz(psi):
        return (np.abs(psi[:, 0]) ** 2 - np.abs(psi[:, 1]) ** 2).real

    def h_exp(psi, m):
        cross = 2 * np.real(np.conj(psi[:, 0]) * psi[:, 1])
        return ks * cross + m * sz(psi)

    def force(psi, m):
        om = np.hypot(ks, m)
        return -g * np.sum(w * (sz(psi) + m / om))

    def rhs(psi, m, mdot):
        dpsi = -1j * np.column_stack([
            m * psi[:, 0] + ks * psi[:, 1],
            ks * psi[:, 0] - m * psi[:, 1]])
        return dpsi, mdot, force(psi, m)

    psi = ground(m_init)
    m, mdot = m_init, v0
    n_steps = int(t_end / h)
    rec_every = max(1, n_steps // 4000)
    traj = []
    e0 = None
    for i in range(n_steps):
        if i % rec_every == 0:
            om = np.hypot(ks, m)
            e_exc = np.sum(w * (h_exp(psi, m) + om))
            e_tot = 0.5 * mdot ** 2 + g * e_exc
            if e0 is None:
                e0 = e_tot
            traj.append((i * h, m, mdot, e_exc, e_tot - e0))
        k1 = rhs(psi, m, mdot)
        k2 = rhs(psi + h / 2 * k1[0], m + h / 2 * k1[1], mdot + h / 2 * k1[2])
        k3 = rhs(psi + h / 2 * k2[0], m + h / 2 * k2[1], mdot + h / 2 * k2[2])
        k4 = rhs(psi + h * k3[0], m + h * k3[1], mdot + h * k3[2])
        psi = psi + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        m = m + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        mdot = mdot + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    tr = pd.DataFrame(traj, columns=["eta", "M", "Mdot", "E_exc", "dE"])
    # crossing diagnostics: v_c at the FIRST upward zero crossing of M
    mm = tr["M"].to_numpy()
    up = np.flatnonzero((mm[:-1] < 0) & (mm[1:] >= 0))
    ic = int(up[0]) if len(up) else int(np.argmin(np.abs(mm)))
    v_c = abs(float(tr["Mdot"].iloc[ic]))
    m_max = float(tr["M"].max())
    turned = bool((tr["Mdot"].iloc[ic:] < 0).any())
    n_pumped = v_c ** 1.5 / (8 * np.pi ** 3)     # Phase 5a closed form
    m_max_pred = v_c ** 2 / (4 * g * n_pumped) if g > 0 else np.inf
    return {"traj": tr, "v_c": v_c, "m_max": m_max,
            "m_max_pred": m_max_pred, "turned_around": turned,
            "energy_drift": float(np.max(np.abs(tr["dE"]))),
            "trapped": turned and m_max < 0.9 * abs(m_init)}


# --------------------------------------------------- b) directional glide
def alpha_dipole(df, cov, omega_m=OM0):
    """Fit a sky dipole IN THE GLIDE EXPONENT: alpha(n) = alpha + A.n"""
    z = df["zHD"].to_numpy()
    r = df["MU_SH0ES"].to_numpy() - mu_model(z, df["zHEL"].to_numpy(), omega_m)
    gam = 5 * np.log10(1 + z)
    n = unit_vectors(df["RA"].to_numpy(), df["DEC"].to_numpy())
    X = np.column_stack([-np.ones_like(z), gam, gam[:, None] * n])
    beta, pcov, chi2 = gls(X, r, cov)
    _, _, chi2_iso = gls(X[:, :2], r, cov)
    A = beta[2:]
    Acov = pcov[2:, 2:]
    amp = np.linalg.norm(A)
    u = A / amp
    return {"alpha_mono": beta[1], "A_vec": A, "amp": amp,
            "sigma_amp": float(np.sqrt(u @ Acov @ u)),
            "ra_deg": float(np.degrees(np.arctan2(A[1], A[0])) % 360),
            "dec_deg": float(np.degrees(np.arcsin(A[2] / amp))),
            "delta_chi2_3dof": chi2_iso - chi2}


# ---------------------------------------------------- c) pipeline closure
def everpresent_alpha_prediction(df, cov, mu_amp=0.3, omega_m=OM0,
                                 omega_l_band=None):
    """What alpha would the Phase 1 fitter report if Everpresent Lambda
    were true?  Exact (noise-free) GLS pushforward of each surviving
    realization's H(z) through the glide design with the Pantheon+
    covariance weights.

    omega_l_band = (lo, hi): additionally condition on realizations whose
    Omega_L(today) falls in the observationally acceptable window --
    without this, low-mu realizations are essentially matter-only and the
    fitter reports the (huge) no-dark-energy mismatch, not fluctuations.
    """
    res = run_realizations(mu_amp)
    alive = res["alive"].copy()
    if omega_l_band is not None:
        ol = res["omega_l"]
        alive &= np.isfinite(ol) & (ol > omega_l_band[0]) & (ol < omega_l_band[1])
    a_grid = np.exp(res["lna_fit"])              # covers z in [0, 3]
    z_grid = 1.0 / a_grid - 1.0                  # decreasing in index? no:
    # lna_fit increases -> a increases -> z decreases; flip to z-increasing
    order = np.argsort(z_grid)
    z_sorted = z_grid[order]
    rho_l = res["rho_l_hist"][order][:, alive]
    # the integrator's crunch guard runs BEFORE each rho_L update, so the
    # final stored row is unchecked: a survivor can sit one step from
    # crunching today.  Those are dying universes, not observers -- drop
    # them here and say so.
    h2 = OM0 * (1 + z_sorted[:, None]) ** 3 + rho_l
    ok = (h2 > 0).all(axis=0)
    n_dropped = int((~ok).sum())
    if n_dropped:
        print(f"    (dropped {n_dropped} realizations within one step of "
              f"crunching inside z<3)")
    rho_l = rho_l[:, ok]
    h_real = np.sqrt(OM0 * (1 + z_sorted[:, None]) ** 3 + rho_l)
    h_ref = np.sqrt(OM0 * (1 + z_sorted) ** 3 + (1 - OM0))
    # cumulative int dz / H from z=0, trapezoid on the sorted grid
    dz = np.diff(z_sorted)
    def cumint(inv_h):
        seg = 0.5 * (inv_h[1:] + inv_h[:-1]) * (dz if inv_h.ndim == 1
                                                else dz[:, None])
        return np.concatenate([np.zeros((1,) + inv_h.shape[1:]),
                               np.cumsum(seg, axis=0)])
    I_real = cumint(1.0 / h_real)
    I_ref = cumint(1.0 / h_ref)
    z_sn = df["zHD"].to_numpy()
    dmu = np.empty((len(z_sn), I_real.shape[1]))
    for j in range(I_real.shape[1]):
        dmu[:, j] = 5 * np.log10(
            np.interp(z_sn, z_sorted, I_real[:, j])
            / np.interp(z_sn, z_sorted, I_ref))
    # GLS pushforward, all realizations at once
    X = np.column_stack([-np.ones_like(z_sn), 5 * np.log10(1 + z_sn)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    pcov = np.linalg.inv(Xw.T @ Xw)
    Rw = solve_triangular(L, dmu, lower=True)
    betas = pcov @ (Xw.T @ Rw)                   # shape (2, n_alive)
    return betas[1]                              # predicted alpha per realization


def main():
    FIG_DIR.mkdir(exist_ok=True)

    print("=== (a) coupled sweep ===")
    runs = {}
    for g in (0.0, 3.0, 5.0, 10.0, 30.0):
        r = coupled_sweep(g)
        runs[g] = r
        print(f"  g={g:5.1f}: v_c={r['v_c']:.3f}  M_max={r['m_max']:8.3f}  "
              f"predicted {r['m_max_pred']:8.3f}  turned={r['turned_around']}"
              f"  trapped={r['trapped']}  |dE|max={r['energy_drift']:.2e}")

    df, cov = load_cut_sample()

    print("=== (b) directional glide ===")
    d = alpha_dipole(df, cov)
    print(f"  alpha monopole {d['alpha_mono']:+.5f}; dipole |A|="
          f"{d['amp']:.4f} +/- {d['sigma_amp']:.4f} toward "
          f"(RA {d['ra_deg']:.0f}, DEC {d['dec_deg']:+.0f}); "
          f"dchi2(3 dof) = {d['delta_chi2_3dof']:.2f}")

    print("=== (c) Everpresent-Lambda -> glide closure ===")
    print("  unconditioned (fitter sees the full model mismatch):")
    for mu_amp in (0.03, 0.3):
        ap = everpresent_alpha_prediction(df, cov, mu_amp)
        print(f"    mu={mu_amp}: n={len(ap)}  alpha_pred median "
              f"{np.median(ap):+.4f}")
    print("  conditioned on Omega_L(today) in [0.60, 0.75]:")
    stats = {}
    for mu_amp in (0.1, 0.3, 1.0):
        ap = everpresent_alpha_prediction(df, cov, mu_amp,
                                          omega_l_band=(0.60, 0.75))
        frac_1sig = float(np.mean(np.abs(ap - ALPHA_MEAS) < SIGMA_ALPHA_MEAS))
        stats[mu_amp] = (ap, frac_1sig)
        print(f"    mu={mu_amp}: n={len(ap)}  alpha_pred median "
              f"{np.median(ap):+.4f}, 16-84% [{np.percentile(ap,16):+.4f}, "
              f"{np.percentile(ap,84):+.4f}], frac within 1 sigma of "
              f"measurement: {frac_1sig:.2f}")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    for g, color in ((0.0, "0.6"), (3.0, "#1a6fb5"), (5.0, "#7b3fa0"),
                     (10.0, "#c2452f"), (30.0, "#2e7d32")):
        tr = runs[g]["traj"]
        ax.plot(tr["eta"], tr["M"], color=color, lw=1.2, label=f"g={g:g}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel(r"$\eta$"); ax.set_ylabel(r"condensate $M(\eta)$")
    ax.set_title("moduli trapping by pumped fermions")
    ax.legend(fontsize=8)
    ax = axes[1]
    gs = np.array([3.0, 5.0, 10.0, 30.0])
    ax.loglog(gs, [runs[g]["m_max"] for g in gs], "o", color="#1a6fb5",
              label="measured $M_{max}$")
    ax.loglog(gs, [runs[g]["m_max_pred"] for g in gs], "k--",
              label=r"predicted $v_c^2/(4 g n)$")
    ax.set_xlabel("coupling $g$"); ax.set_ylabel(r"$M_{max}$")
    ax.set_title("constant-drag prediction"); ax.legend(fontsize=8)
    ax = axes[2]
    for mu_amp, color in ((0.3, "#c2452f"), (1.0, "#2e7d32")):
        ap, _ = stats[mu_amp]
        ax.hist(ap, bins=40, range=(-0.15, 0.15), density=True, alpha=0.5,
                color=color, label=rf"$\mu={mu_amp}$ predicted $\alpha$")
    ax.axvline(ALPHA_MEAS, color="k", label="measured")
    ax.axvspan(ALPHA_MEAS - SIGMA_ALPHA_MEAS, ALPHA_MEAS + SIGMA_ALPHA_MEAS,
               color="k", alpha=0.12)
    ax.set_xlabel(r"$\alpha$ the glide fitter would report")
    ax.set_ylabel("density"); ax.legend(fontsize=8)
    ax.set_title("Everpresent $\\Lambda$ vs the measured glide")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "phase6_winds.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'phase6_winds.png'}")


if __name__ == "__main__":
    main()
