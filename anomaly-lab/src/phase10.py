"""Phase 10: closed-form theory of light-cone Model 1, and the reconciliation.

The literature's Everpresent-Lambda Model 1 (Ahmed-Dodelson-Greene-
Sorkin) drives the noise with the past LIGHT CONE 4-volume
V_lc(t) = (4 pi/3) int_0^t a(t')^3 chi(t',t)^3 dt', chi = eta(t)-eta(t'),
not the comoving 4-volume used in Phases 3-8.  Three exact matter-era
consequences (docs/lightcone_model1.md):

  L1 (volume law)    V_lc = (3 pi / 55) t^4
                     [shape integral int_0^1 u^2 (1-u^{1/3})^3 du = 1/660]
  L2 (exact tracking) rho_L,typ / rho_m = const: dln V_lc/dln a = 6 and
                     V_lc^{-1/2} ~ t^{-2} ~ rho_m -- Lambda is genuinely
                     "everpresent", order the ambient density at every epoch
  L3 (constant boundary) b = (Om/mu) a^{-3} sqrt(V_lc)
                        = (4/9) sqrt(3 pi/55) / mu  =  0.18398 / mu

With b constant, the OU reduction (exact for ANY volume clock) gives:
survival = exp(-lambda(b) * tau) with lambda(b) from the Weber zeros
(Phase 9), tau = ln V_lc = 6 ln a + const; and the conditional vacuum
energy is Omega_L = x/(x+b) with x drawn from the b-boundary
quasi-stationary distribution p(x) ~ D_{nu_1(b)}(x) e^{-x^2/4}, x > -b.

The cubic in chi is expanded into four running moments so V_lc updates
in O(1) per step:  V_lc = (4pi/3)[eta^3 M0 - 3 eta^2 M1 + 3 eta M2 - M3],
M_k = int a^3 eta'^k dt'.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.special import pbdv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase9 import lam_of_b  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM0 = 0.334
A_START = 2.9e-4          # matter-radiation equality-ish; radiation omitted
DLNA = 2e-3
B_CONST = (4.0 / 9.0) * np.sqrt(3 * np.pi / 55)   # = 0.18398... (times 1/mu)
ALPHA_MEAS, SIGMA_ALPHA_MEAS = 0.00528, 0.01535


def run_lightcone(mu_amp, n_real, seed=20260719, keep_history_for=None,
                  history_lna_start=None, snapshot_lna=()):
    """Vectorized light-cone Model 1 integrator, a from A_START to 1.

    keep_history_for: optional index array; rho_L history (from z<3 by
    default, or from history_lna_start) is stored only for those
    realizations (two-pass memory trick).
    snapshot_lna: optional ln(a) values; x = S/sqrt(V) is recorded for
    ALL realizations at the nearest grid step (dead ones stay frozen at
    their death values -- filter with `alive` / `lna_death`).  Neither
    option touches the RNG stream, so runs with identical (mu_amp,
    n_real, seed) are realization-for-realization identical.
    Returns final state + per-step diagnostics.
    """
    rng = np.random.default_rng(seed)
    lna = np.arange(np.log(A_START), 0.0 + DLNA / 2, DLNA)
    i_zfit = np.searchsorted(
        lna, np.log(1.0 / 4.0) if history_lna_start is None
        else history_lna_start)
    snap_idx = np.array([int(np.argmin(np.abs(lna - s)))
                         for s in snapshot_lna], dtype=int)
    x_snap = np.zeros((len(snap_idx), n_real))
    # analytic matter-era pre-history seed (else the first-step rho_L is
    # the mu/sqrt(dV) singular-start artifact, cf. LOG.md Phase 3):
    # a = C t^{2/3}, eta = 3 t^{1/3}/C, M_k = 3^k C^{3-k} t^{3+k/3}/(3+k/3)
    t0 = (2.0 / 3.0) * A_START ** 1.5 / np.sqrt(OM0)
    C = A_START / t0 ** (2.0 / 3.0)
    t = np.full(n_real, t0)
    eta = np.full(n_real, 3.0 * t0 ** (1.0 / 3.0) / C)
    M = np.stack([np.full(n_real, 3.0 ** k * C ** (3 - k)
                          * t0 ** (3 + k / 3.0) / (3 + k / 3.0))
                  for k in range(4)])
    V0 = (4 * np.pi / 3) * (eta[0] ** 3 * M[0, 0] - 3 * eta[0] ** 2 * M[1, 0]
                            + 3 * eta[0] * M[2, 0] - M[3, 0])
    assert abs(V0 / ((3 * np.pi / 55) * t0 ** 4) - 1) < 1e-10
    V = np.full(n_real, V0)
    S = rng.standard_normal(n_real) * np.sqrt(V0)     # OU-stationary seed
    rho_l = mu_amp * S / V if mu_amp > 0 else np.zeros(n_real)
    alive = np.ones(n_real, dtype=bool)
    lna_death = np.full(n_real, np.inf)
    surv_frac, v_det, b_mean = [], [], []
    hist = (np.zeros((len(lna) - i_zfit, len(keep_history_for)))
            if keep_history_for is not None else None)
    for i, ln_a in enumerate(lna):
        a = np.exp(ln_a)
        rho_m = OM0 * a ** -3
        crunch = alive & (rho_m + rho_l <= 0)
        lna_death[crunch] = ln_a
        alive &= ~crunch
        h = np.sqrt(np.where(alive, rho_m + rho_l, 1.0))
        dt = DLNA / h
        # moments use eta at t' (start of step); then eta advances
        a3dt = a ** 3 * dt
        for k in range(4):
            M[k] += np.where(alive, a3dt * eta ** k, 0.0)
        eta = np.where(alive, eta + dt / a, eta)
        t = np.where(alive, t + dt, t)
        v_new = (4 * np.pi / 3) * (eta ** 3 * M[0] - 3 * eta ** 2 * M[1]
                                   + 3 * eta * M[2] - M[3])
        dv = np.clip(v_new - V, 0.0, None)
        S = np.where(alive, S + rng.standard_normal(n_real) * np.sqrt(dv), S)
        V = np.where(alive, v_new, V)
        rho_l = np.where(V > 0, mu_amp * S / np.maximum(V, 1e-300), 0.0)
        surv_frac.append(alive.mean())
        v_det.append(V[alive].mean() if alive.any() else np.nan)
        if alive.any() and mu_amp > 0:
            b_mean.append((OM0 / mu_amp) * a ** -3
                          * np.sqrt(V[alive]).mean())
        else:
            b_mean.append(np.nan)
        if hist is not None and i >= i_zfit:
            hist[i - i_zfit] = rho_l[keep_history_for]
        if len(snap_idx):
            for j in np.flatnonzero(snap_idx == i):
                x_snap[j] = np.where(
                    V > 0, S / np.sqrt(np.maximum(V, 1e-300)), 0.0)
    omega_l = np.where(alive, rho_l / (OM0 + rho_l), np.nan)
    x_final = np.where(V > 0, S / np.sqrt(np.maximum(V, 1e-300)), 0.0)
    return {"lna": lna, "alive": alive, "omega_l": omega_l,
            "x_final": x_final, "t": t, "V": V,
            "surv_frac": np.array(surv_frac), "v_det": np.array(v_det),
            "b_mean": np.array(b_mean), "lna_death": lna_death,
            "hist": hist, "lna_fit": lna[i_zfit:],
            "x_snap": x_snap, "snap_lna": lna[snap_idx]}


# ----------------------------------------------------------- L1-L3 checks
def volume_law_check():
    """mu=0: V_lc against (3 pi/55) t^4 and dlnV/dlna against 6."""
    res = run_lightcone(0.0, 2)
    v, t = res["V"][0], res["t"][0]
    ratio = v / ((3 * np.pi / 55) * t ** 4)
    lnv = np.log(res["v_det"])
    slope = np.polyfit(res["lna"][500:2500], lnv[500:2500], 1)[0]
    return ratio, slope


def qsd_density(b, x):
    """Quasi-stationary density of OU killed at -b: D_nu1(x) e^{-x^2/4}."""
    nu1 = 2 * lam_of_b(b)
    p = np.where(x > -b, pbdv(nu1, x)[0] * np.exp(-x ** 2 / 4), 0.0)
    p = np.clip(p, 0.0, None)
    return p / np.trapezoid(p, x)


def main():
    FIG_DIR.mkdir(exist_ok=True)

    print("=== L1/L2: volume law and clock rate (mu=0) ===")
    ratio, slope = volume_law_check()
    print(f"  V_lc / [(3 pi/55) t^4] = {ratio:.5f}   dlnV/dlna = {slope:.4f} (exact: 6)")

    print("=== L3 + mortality: survival exponent vs Weber hazard ===")
    for mu in (0.10, 0.15, 0.25):
        res = run_lightcone(mu, 200_000)
        b_th = B_CONST / mu
        b_emp = np.nanmedian(res["b_mean"][200:2000])
        # measured decay rate of ln survival per ln a (matter era window)
        sel = slice(200, 2600)
        r = np.polyfit(res["lna"][sel], np.log(res["surv_frac"][sel]), 1)[0]
        lam_pred = lam_of_b(b_th + 0.5826 * np.sqrt(6 * DLNA))   # BGK shift
        print(f"  mu={mu}: b theory {b_th:.3f} empirical {b_emp:.3f} | "
              f"d ln S/d ln a measured {r:+.4f} vs -6*lambda = {-6*lam_pred:+.4f} | "
              f"survivors {res['alive'].sum()}/200000")

    print("=== conditional Omega_L vs QSD prediction (mu=0.10) ===")
    res = run_lightcone(0.10, 200_000)
    b_th = B_CONST / 0.10
    x = res["x_final"][res["alive"]]
    ol = res["omega_l"][res["alive"]]
    xg = np.linspace(-b_th + 1e-3, 8, 1200)
    p_qsd = qsd_density(b_th, xg)
    # KS against the QSD
    cdf_th = np.cumsum(p_qsd) * (xg[1] - xg[0])
    xs = np.sort(x)
    ks = float(np.max(np.abs(np.arange(1, len(xs) + 1) / len(xs)
                             - np.interp(xs, xg, cdf_th))))
    frac_window = float(((ol > 0.60) & (ol < 0.75)).mean())
    p_window = float(np.trapezoid(
        p_qsd * ((xg > 1.5 * b_th) & (xg < 3.0 * b_th)), xg))
    print(f"  n survivors {len(x)}; KS(x | QSD_b) = {ks:.4f}")
    print(f"  P(Omega_L in [0.6, 0.75]): measured {frac_window:.4f}  "
          f"QSD-predicted {p_window:.4f}")
    print(f"  viable-universe rate: survival x window = "
          f"{res['alive'].mean() * frac_window:.2e}")

    print("=== glide closure on viable light-cone universes (mu=0.10) ===")
    keep = np.flatnonzero(np.isfinite(res["omega_l"])
                          & (res["omega_l"] > 0.60) & (res["omega_l"] < 0.75))
    res_h = run_lightcone(0.10, 200_000, keep_history_for=keep)
    alpha_pred = closure_alpha_from_history(res_h, keep)
    if len(alpha_pred):
        frac_pass = float(np.mean(np.abs(alpha_pred - ALPHA_MEAS)
                                  < SIGMA_ALPHA_MEAS))
        print(f"  n = {len(alpha_pred)}; alpha_pred median "
              f"{np.median(alpha_pred):+.4f} "
              f"(16-84% [{np.percentile(alpha_pred, 16):+.4f}, "
              f"{np.percentile(alpha_pred, 84):+.4f}]); "
              f"pass rate {frac_pass:.3f}")

    # ---- figure
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    for mu, color in ((0.10, "#1a6fb5"), (0.15, "#7b3fa0"), (0.25, "#c2452f")):
        r2 = run_lightcone(mu, 50_000)
        ax.semilogy(r2["lna"], r2["surv_frac"], color=color, lw=1.4,
                    label=rf"$\mu={mu}$ measured")
        lam = lam_of_b(B_CONST / mu + 0.5826 * np.sqrt(6 * DLNA))
        ax.semilogy(r2["lna"], np.exp(-6 * lam * (r2["lna"] - r2["lna"][0])),
                    "--", color=color, lw=1)
    ax.set_xlabel(r"$\ln a$"); ax.set_ylabel(r"$P(\mathrm{survival})$")
    ax.set_title("light-cone Model 1: closed-form mortality")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.hist(x, bins=50, density=True, alpha=0.55, color="#1a6fb5",
            label=rf"survivors, $\mu=0.1$ (n={len(x)})")
    ax.plot(xg, p_qsd, "k--", label=rf"QSD at $b={b_th:.2f}$ (Weber)")
    ax.set_xlabel(r"$x = \rho_\Lambda \sqrt{V}/\mu$"); ax.set_ylabel("density")
    ax.set_title("conditional vacuum: parameter-free"); ax.legend(fontsize=8)
    ax = axes[2]
    if len(alpha_pred):
        ax.hist(alpha_pred, bins=30, density=True, alpha=0.6, color="#2e7d32",
                label=rf"viable universes (n={len(alpha_pred)})")
    ax.axvspan(ALPHA_MEAS - SIGMA_ALPHA_MEAS, ALPHA_MEAS + SIGMA_ALPHA_MEAS,
               color="k", alpha=0.15, label="measured glide")
    ax.set_xlabel(r"$\alpha$ the glide fitter reports"); ax.set_ylabel("density")
    ax.set_title("reconciliation: SN test of light-cone Model 1")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lightcone_model1.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'lightcone_model1.png'}")


def closure_alpha_from_history(res, keep):
    """Phase 6c pushforward for the stored survivor histories."""
    from data_io import load_cut_sample
    from phase6 import everpresent_alpha_prediction  # noqa: F401 (machinery ref)
    df, cov = load_cut_sample()
    z_grid = 1.0 / np.exp(res["lna_fit"]) - 1.0
    order = np.argsort(z_grid)
    z_s = z_grid[order]
    rho = res["hist"][order]
    ok_col = np.isfinite(res["omega_l"][keep])
    rho = rho[:, ok_col]
    h2 = OM0 * (1 + z_s[:, None]) ** 3 + rho
    good = (h2 > 0).all(axis=0)
    rho = rho[:, good]
    if rho.shape[1] == 0:
        return np.array([])
    h_real = np.sqrt(OM0 * (1 + z_s[:, None]) ** 3 + rho)
    h_ref = np.sqrt(OM0 * (1 + z_s) ** 3 + (1 - OM0))
    dz = np.diff(z_s)

    def ci(ih):
        seg = 0.5 * (ih[1:] + ih[:-1]) * (dz if ih.ndim == 1 else dz[:, None])
        return np.concatenate([np.zeros((1,) + ih.shape[1:]),
                               np.cumsum(seg, axis=0)])

    I_r, I_0 = ci(1.0 / h_real), ci(1.0 / h_ref)
    z_sn = df["zHD"].to_numpy()
    dmu = np.column_stack([
        5 * np.log10(np.interp(z_sn, z_s, I_r[:, j]) / np.interp(z_sn, z_s, I_0))
        for j in range(I_r.shape[1])])
    X = np.column_stack([-np.ones_like(z_sn), 5 * np.log10(1 + z_sn)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    pc = np.linalg.inv(Xw.T @ Xw)
    Rw = solve_triangular(L, dmu, lower=True)
    return (pc @ (Xw.T @ Rw))[1]


if __name__ == "__main__":
    main()
