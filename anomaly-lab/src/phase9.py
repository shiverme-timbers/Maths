"""Phase 9: the Weber backbone — exact finite-boundary mortality.

The killed-OU eigenproblem with absorbing boundary at -b transforms
(psi = e^{x^2/4} phi) into the Weber / parabolic cylinder equation, so
the survival (hazard) exponent is EXACTLY

    lambda(b) = nu_1(b) / 2 ,   where nu_1 is the smallest positive
                                 index root of  D_nu(-b) = 0,

with lambda(0) = 1/2 (Phase 8's asymptote, since D_nu(0)=0 at nu=1) and
the linear correction lambda(b) ~ 1/2 - b/sqrt(2*pi).  The same Weber
equation, at complex index nu = -1 - i Delta^2/(2v), is Zener's exact
solution of the level-crossing problem of Phases 4-6: both hemispheres
of this lab are asymptotics of one special function
(docs/weber_backbone.md).

This module turns that into a zero-parameter prediction of the FULL
survival curve of the Phase 8 cosmological simulation:

    S_pred(tau) = exp( - int lambda(b(tau')) dtau' )

with b(tau) = (Om/mu) a^{-3} sqrt(V), the empirical (mean-field)
absorbing boundary along the run, under the adiabatic (quasi-stationary)
hazard approximation.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import pbdv

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM0 = 0.334
LNA0, DLNA = np.log(1e-3), 2e-3


# ------------------------------------------------ lambda(b) via Weber zeros
def lam_of_b(b, nu_max=1.1):
    """Smallest positive nu with D_nu(-b) = 0, halved.  lambda(0) = 1/2."""
    if b > 6.5:
        return 0.0                      # < 1e-7; below any effect here
    f = lambda nu: pbdv(nu, -b)[0]
    nus = np.linspace(1e-9, nu_max, 120)
    vals = np.array([f(n) for n in nus])
    idx = np.flatnonzero(vals[:-1] * vals[1:] < 0)
    if len(idx) == 0:
        return 0.0
    i = idx[0]
    return brentq(f, nus[i], nus[i + 1], xtol=1e-13) / 2.0


def lam_table(bs=None):
    if bs is None:
        bs = np.concatenate([np.linspace(0, 3, 61), np.linspace(3.1, 6.5, 18)])
    return bs, np.array([lam_of_b(b) for b in bs])


# ------------------------------------- instrumented cosmological integrator
def run_recorded(mu_amp, n_real, lna_end, dlna=DLNA, seed=20260719):
    """Phase 8 integrator, additionally recording per step: alive fraction,
    mean tau = ln V and mean boundary b over the currently-alive set."""
    rng = np.random.default_rng(seed)
    lna = np.arange(LNA0, lna_end + dlna / 2, dlna)
    a0 = np.exp(LNA0)
    v0 = (2.0 / 9.0) * a0 ** 4.5 / np.sqrt(OM0)
    S = rng.standard_normal(n_real) * np.sqrt(v0)
    V = np.full(n_real, v0)
    rho_l = mu_amp * S / V
    alive = np.ones(n_real, dtype=bool)
    tau_death = np.full(n_real, np.inf)
    tau_m, b_m = [], []
    for ln_a in lna:
        a = np.exp(ln_a)
        rho_m = OM0 * a ** -3
        crunch = alive & (rho_m + rho_l <= 0)
        tau_death[crunch] = np.log(V[crunch])
        alive &= ~crunch
        h = np.sqrt(np.where(alive, rho_m + rho_l, 1.0))
        dv = a ** 3 * (dlna / h)
        S = np.where(alive, S + rng.standard_normal(n_real) * np.sqrt(dv), S)
        V = np.where(alive, V + dv, V)
        rho_l = mu_amp * S / np.maximum(V, 1e-300)
        if alive.any():
            tau_m.append(np.log(V[alive]).mean())
            b_m.append((OM0 / mu_amp) * a ** -3 * np.sqrt(V[alive]).mean())
    tau_m = np.array(tau_m)
    dtau_step = np.diff(tau_m, prepend=tau_m[0])
    return {"tau_death": tau_death, "tau": tau_m, "dtau_step": dtau_step,
            "b": np.array(b_m), "n_real": n_real,
            "tau_end": float(np.log(V[alive]).mean()) if alive.any() else np.nan}


# ----------------------------------------------------- survival prediction
def survival_curves(rec, n_grid=400):
    """Measured survival (exact, from per-realization death times) and the
    Weber-hazard prediction, both on a common tau grid.

    The measured curve is S(tau) = P(tau_death > tau).  The prediction
    integrates lambda(b(tau)) dtau, with b(tau) interpolated from the
    mean-alive boundary trajectory (b varies slowly, so the mild bias of
    the mean-alive axis affects only the mapping, not the survival axis).
    """
    td = rec["tau_death"]
    finite = td[np.isfinite(td)]
    taus = np.linspace(finite.min(), rec["tau_end"], n_grid)
    meas = np.array([(td > t).mean() for t in taus])
    bs, lams = lam_table()
    b_on_grid = np.interp(taus, rec["tau"], rec["b"])
    lam = np.interp(b_on_grid, bs, lams)
    dtau = np.diff(taus, prepend=taus[0])
    pred = np.exp(-np.cumsum(lam * dtau))
    return taus, meas, pred


def tail_slope(tau, surv, n_real, window=4.0, min_count=30):
    hi = tau[-1]
    sel = (tau > hi - window) & (surv * n_real > min_count) & (surv > 0)
    return float(np.polyfit(tau[sel], np.log(surv[sel]), 1)[0])


# ------------------------------------ exact killed Fokker-Planck solution
def fp_survival(rec, taus, dx=0.01, x_max=10.0, dtau=0.005,
                continuity_correction=True):
    """Exact survival of OU killed at the moving boundary -b(tau):
    Crank-Nicolson on  d_tau p = 1/2 d_x^2 p + 1/2 d_x(x p),  p(x, tau0)
    = N(0,1), absorbing (p=0) below -b(tau).  The operator is
    tau-independent, so the banded CN matrix is factored once.  Still
    zero free parameters: this tests the OU reduction itself, with no
    adiabatic (quasi-stationary) approximation.

    continuity_correction: the Monte Carlo monitors the barrier only once
    per grid step of size dtau_MC, which absorbs less than a continuous
    barrier.  The exact classical correction (Broadie-Glasserman-Kou /
    Chernoff) shifts the continuum barrier outward by beta*sqrt(dtau_MC)
    with beta = -zeta(1/2)/sqrt(2*pi) = 0.582597 -- also parameter-free."""
    from scipy.linalg import solve_banded

    x = np.arange(-x_max, x_max + dx / 2, dx)
    n = len(x)
    # L p = 1/2 p'' + 1/2 (x p)' discretized with central differences
    # row i:  L p |_i = (p_{i+1} - 2 p_i + p_{i-1})/(2 dx^2)
    #                 + p_i / 2 + x_i (p_{i+1} - p_{i-1})/(4 dx)
    main = -1.0 / dx ** 2 + 0.5 * np.ones(n)
    upper = 0.5 / dx ** 2 + x[:-1] / (4 * dx)          # coeff of p_{i+1}
    lower = 0.5 / dx ** 2 - x[1:] / (4 * dx)           # coeff of p_{i-1}

    def apply_L(p):
        out = main * p
        out[:-1] += upper * p[1:]
        out[1:] += lower * p[:-1]
        return out

    # CN banded matrix (I - dtau/2 L), factored implicitly via solve_banded
    ab = np.zeros((3, n))
    ab[0, 1:] = -dtau / 2 * upper
    ab[1, :] = 1.0 - dtau / 2 * main
    ab[2, :-1] = -dtau / 2 * lower
    p = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    tau_grid = np.arange(taus[0], taus[-1] + dtau / 2, dtau)
    b_on = np.interp(tau_grid, rec["tau"], rec["b"])
    if continuity_correction:
        beta_bgk = 0.5825971579390107      # -zeta(1/2)/sqrt(2 pi)
        dtau_mc = np.interp(tau_grid, rec["tau"], rec["dtau_step"])
        b_on = b_on + beta_bgk * np.sqrt(np.clip(dtau_mc, 0, None))
    surv = np.empty(len(tau_grid))
    for i, (t, b) in enumerate(zip(tau_grid, b_on)):
        p[x < -b] = 0.0
        surv[i] = np.trapezoid(p, x)
        rhs = p + dtau / 2 * apply_L(p)
        p = solve_banded((1, 1), ab, rhs)
    return np.interp(taus, tau_grid, surv / surv[0])


# ------------------------------------------------- attribution audit
def ou_mc_survival(rec, taus, n=400_000, seed=7):
    """Pure OU paths killed discretely on the SAME (dtau_i, b_i) schedule
    as the cosmological run.  Comparing this to (i) fp_survival isolates
    the FP+BGK machinery error, and to (ii) the cosmological measurement
    isolates the mean-field single-b(tau) approximation."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    alive = np.ones(n, bool)
    td = np.full(n, np.inf)
    for i in range(len(rec["tau"])):
        dt = rec["dtau_step"][i]
        hit = alive & (x <= -rec["b"][i])
        td[hit] = rec["tau"][i]
        alive &= ~hit
        if dt > 0:
            x = np.where(alive, x - 0.5 * x * dt
                         + rng.standard_normal(n) * np.sqrt(dt), x)
    return np.array([(td > t).mean() for t in taus])


def main():
    FIG_DIR.mkdir(exist_ok=True)
    print("=== lambda(b): exact values from D_nu(-b) = 0 ===")
    print(f"  lambda(0)   = {lam_of_b(0.0):.12f}   (theorem: 1/2)")
    d = (lam_of_b(0.0) - lam_of_b(1e-4)) / 1e-4
    print(f"  -dlam/db(0) = {d:.6f}   (theorem: 1/sqrt(2 pi) = {1/np.sqrt(2*np.pi):.6f})")

    print("=== zero-parameter survival-curve prediction (mu=0.3, 400k) ===")
    rec = run_recorded(0.3, 400_000, 4.0)
    taus, meas, pred = survival_curves(rec)
    exact = fp_survival(rec, taus)
    sel = (meas < 0.995) & (meas * rec["n_real"] > 100)
    rms_ad = float(np.sqrt(np.mean((np.log(pred[sel]) - np.log(meas[sel])) ** 2)))
    rms_fp = float(np.sqrt(np.mean((np.log(exact[sel]) - np.log(meas[sel])) ** 2)))
    print(f"  RMS log-survival, adiabatic Weber hazard: {rms_ad:.3f}")
    print(f"  RMS log-survival, exact Fokker-Planck:    {rms_fp:.3f}  "
          f"({sel.sum()} points)")
    sl_m = tail_slope(taus, meas, rec["n_real"])
    sl_f = tail_slope(taus, exact, rec["n_real"])
    sl_p = tail_slope(taus, pred, rec["n_real"])
    print(f"  tail slope: measured {sl_m:+.4f}  FP {sl_f:+.4f}  "
          f"adiabatic {sl_p:+.4f}  (asymptote -0.5)")

    print("=== attribution audit ===")
    ou = ou_mc_survival(rec, taus)
    rms_ou_fp = float(np.sqrt(np.mean(
        (np.log(ou[sel]) - np.log(exact[sel])) ** 2)))
    rms_ou_mc = float(np.sqrt(np.mean(
        (np.log(ou[sel]) - np.log(meas[sel])) ** 2)))
    print(f"  OU-MC vs FP+BGK:   RMS {rms_ou_fp:.3f} (FP machinery)")
    print(f"  OU-MC vs cosmo-MC: RMS {rms_ou_mc:.3f} (mean-field b(tau) "
          f"approximation -- the dominant residual)")

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.2))
    ax = axes[0]
    bs, lams = lam_table()
    ax.plot(bs, lams, color="#1a6fb5", label=r"$\lambda(b) = \nu_1(b)/2$,  $D_\nu(-b)=0$")
    ax.plot(bs, np.clip(0.5 - bs / np.sqrt(2 * np.pi), 0, None), "k--", lw=1,
            label=r"$\frac{1}{2} - b/\sqrt{2\pi}$")
    ax.set_xlabel("boundary depth $b$"); ax.set_ylabel(r"hazard $\lambda$")
    ax.set_title("mortality exponent = Weber index zero")
    ax.set_xlim(0, 4); ax.set_ylim(0, 0.52); ax.legend(fontsize=8)
    ax = axes[1]
    ax.semilogy(taus, meas, color="#1a6fb5", lw=2.2,
                label="measured survival (400k universes)")
    ax.semilogy(taus, exact, "-", color="#2e7d32", lw=1.2,
                label="exact killed Fokker-Planck (0 parameters)")
    ax.semilogy(taus, pred, "--", color="#c2452f", lw=1.2,
                label="adiabatic Weber hazard (0 parameters)")
    ax.set_xlabel(r"$\tau = \ln V$"); ax.set_ylabel(r"$P(\mathrm{survival})$")
    ax.set_ylim(meas[meas > 0].min() * 0.5, 1.2)
    ax.set_title("the vacuum's actuarial table, predicted")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "weber_backbone.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'weber_backbone.png'}")


if __name__ == "__main__":
    main()
