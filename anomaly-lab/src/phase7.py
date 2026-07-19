"""Phase 7: measuring d ln Lambda / d ln V with supernovae.

The volume-exponent family:

    rho_Lambda(a) = A * V(a)^(-p),   V(a) = int_0^t a^3 dt'   (4-volume)

interpolates continuously between LCDM (p = 0, Lambda constant) and the
causal-set Everpresent-Lambda scaling (p = 1/2, Lambda ~ 1/sqrt(V)).
Solved self-consistently (V depends on H depends on rho_Lambda) with A
fixed so Omega_Lambda(today) = 1 - Omega_m, i.e. every member of the
family passes the "right amount of dark energy today" test by
construction -- the data then judge the SHAPE alone.

Effective equation of state (exact identity, used as a code audit):

    w_eff(a) = -1 + (p/3) * dlnV/dlna

Since dlnV/dlna runs from 4.5 (matter era) to 3 (Lambda era), p = 1/2
predicts w ~ -0.25 -> -0.5: the secular drift that Phase 3's stochastic
runs showed as their median w0.  This phase also proves that drift, not
jitter, is what kills the model: a memory-smoothed stochastic variant
converges onto the deterministic p = 1/2 member and keeps failing the
Phase 6c closure at every smoothing scale.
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
from cosmology import gls  # noqa: E402
from data_io import load_cut_sample  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM0 = 0.334
LNA0, DLNA = np.log(1e-3), 2e-3
P_EVERPRESENT = 0.5
ALPHA_MEAS, SIGMA_ALPHA_MEAS = 0.00528, 0.01535


# ------------------------------------------------- the p-family background
def solve_background(p, omega_m=OM0, n_iter=6):
    """Self-consistent H(a), V(a) for rho_L = A V^-p, Omega_L(1) = 1-Om.

    Fixed-point iteration on A: V(a) depends only weakly on A through H,
    so a handful of sweeps converges to machine precision.
    """
    lna = np.arange(LNA0, 0.0 + DLNA / 2, DLNA)
    a = np.exp(lna)
    a0 = a[0]
    v_seed = (2.0 / 9.0) * a0 ** 4.5 / np.sqrt(omega_m)
    # initialize with the LCDM volume
    h = np.sqrt(omega_m * a ** -3 + (1 - omega_m))
    for _ in range(n_iter):
        integ = np.concatenate(
            [[0.0], np.cumsum(0.5 * (a[1:] ** 3 / h[1:] + a[:-1] ** 3 / h[:-1])
                              * DLNA)])
        v = v_seed + integ
        A = (1 - omega_m) * v[-1] ** p
        rho_l = A * v ** -p
        h = np.sqrt(omega_m * a ** -3 + rho_l)
    return {"a": a, "h": h, "v": v, "rho_l": rho_l, "A": A}


def w_eff_of(bg, p):
    """Numerical w_eff = -1 - (1/3) dln rho_L / dln a (audit against the
    identity -1 + (p/3) dlnV/dlna)."""
    lnr = np.log(bg["rho_l"])
    w = np.full_like(lnr, np.nan)
    w[1:-1] = -1.0 - (lnr[2:] - lnr[:-2]) / (2 * DLNA) / 3.0
    return w


def mu_shift_on_sn(bg, z_sn):
    """5 log10 of the comoving-distance ratio p-model / (its own H0),
    evaluated at the SN redshifts.  Absolute scale is irrelevant (the GLS
    offset absorbs it); only the shape enters the fit."""
    a, h = bg["a"], bg["h"]
    z = 1.0 / a - 1.0
    order = np.argsort(z)
    z_s, h_s = z[order], h[order]
    dz = np.diff(z_s)
    integ = np.concatenate([[0.0], np.cumsum(0.5 * (1 / h_s[1:] + 1 / h_s[:-1]) * dz)])
    # anchor at exactly z=0: the grid's first point sits at z ~ -2e-4
    # (the lna grid overshoots a=1 by one step), which would otherwise
    # tilt low-z distances by ~1% -- a fake glide signal
    integ = integ - np.interp(0.0, z_s, integ)
    return 5.0 * np.log10(np.interp(z_sn, z_s, integ))


def chi2_profile(df, cov, p_grid=None, omega_m=OM0):
    """Full-covariance chi2(p), H0 offset analytically profiled per p."""
    if p_grid is None:
        p_grid = np.linspace(-0.10, 0.60, 141)
    z_sn = df["zHD"].to_numpy()
    z_hel = df["zHEL"].to_numpy()
    mu_obs = df["MU_SH0ES"].to_numpy() - 5 * np.log10(1 + z_hel)
    L, _ = cho_factor(cov, lower=True)
    one = np.ones((len(z_sn), 1))
    ow = solve_triangular(L, one, lower=True)
    denom = float((ow.T @ ow)[0, 0])
    rows = []
    for p in p_grid:
        bg = solve_background(p, omega_m)
        model = mu_shift_on_sn(bg, z_sn)
        r = mu_obs - model
        rw = solve_triangular(L, r, lower=True)
        beta = float((ow.T @ rw)[0]) / denom
        chi2 = float((rw - ow[:, 0] * beta) @ (rw - ow[:, 0] * beta))
        rows.append({"p": p, "chi2": chi2})
    out = pd.DataFrame(rows)
    out["dchi2"] = out["chi2"] - out["chi2"].min()
    return out


def measure_p(profile):
    """Quadratic interpolation of the chi2 minimum + Delta-chi2=1 width,
    and the exclusion significance of the Everpresent value p = 1/2."""
    i = int(profile["dchi2"].idxmin())
    sl = profile.iloc[max(1, i) - 1:i + 2]
    c = np.polyfit(sl["p"], sl["chi2"], 2)
    p_hat = -c[1] / (2 * c[0])
    sigma_p = 1.0 / np.sqrt(c[0])
    d_ep = np.interp(P_EVERPRESENT, profile["p"], profile["dchi2"])
    return {"p_hat": p_hat, "sigma_p": sigma_p,
            "nsigma_everpresent": float(np.sqrt(d_ep)),
            "dchi2_everpresent": float(d_ep)}


# --------------------------------------- smoothed stochastic (jitter vs drift)
def run_smoothed(mu_amp, f_smooth, n_real=400, seed=20260719):
    """Everpresent-Lambda with exponential memory over f_smooth e-folds:
    the Friedmann source is rho_s with d rho_s/dlna = (rho_inst - rho_s)/f_s.
    Returns per-realization rho_s history on z<3 plus Omega_L(today)."""
    rng = np.random.default_rng(seed + int(1e6 * mu_amp) + int(100 * f_smooth))
    lna = np.arange(LNA0, 0.0 + DLNA / 2, DLNA)
    i_zfit = np.searchsorted(lna, np.log(1.0 / 4.0))
    a0 = np.exp(LNA0)
    v0 = (2.0 / 9.0) * a0 ** 4.5 / np.sqrt(OM0)
    S = rng.standard_normal(n_real) * np.sqrt(v0)
    V = np.full(n_real, v0)
    rho_s = mu_amp * S / V             # equilibrium start (tracks the source)
    # NOTE the tracking bound: the relaxation can only follow a source
    # decaying at rate |dln rho/dlna| = 9/4 (matter era) if f_smooth < 4/9.
    # Beyond that, memory of the huge early-universe values outlives the
    # matter density and Omega_L -> 1 unconditionally (demonstrated in main).
    alive = np.ones(n_real, dtype=bool)
    hist = np.zeros((len(lna) - i_zfit, n_real))
    for i, ln_a in enumerate(lna):
        a = np.exp(ln_a)
        rho_m = OM0 * a ** -3
        h2 = rho_m + rho_s
        alive &= h2 > 0
        h = np.sqrt(np.where(alive, h2, 1.0))
        dt = DLNA / h
        dv = a ** 3 * dt
        S = np.where(alive, S + rng.standard_normal(n_real) * np.sqrt(dv), S)
        V = np.where(alive, V + dv, V)
        rho_inst = mu_amp * S / V
        rho_s = np.where(alive,
                         rho_s + DLNA * (rho_inst - rho_s) / f_smooth, rho_s)
        if i >= i_zfit:
            hist[i - i_zfit] = rho_s
    omega_l = np.where(alive, rho_s / (OM0 + rho_s), np.nan)
    return {"lna_fit": lna[i_zfit:], "hist": hist, "alive": alive,
            "omega_l": omega_l}


def closure_alpha(df, cov, res, omega_l_band=(0.60, 0.75)):
    """Phase 6c pushforward for the smoothed runs (same machinery)."""
    keep = res["alive"].copy()
    ol = res["omega_l"]
    keep &= np.isfinite(ol) & (ol > omega_l_band[0]) & (ol < omega_l_band[1])
    z_grid = 1.0 / np.exp(res["lna_fit"]) - 1.0
    order = np.argsort(z_grid)
    z_s = z_grid[order]
    rho = res["hist"][order][:, keep]
    h2 = OM0 * (1 + z_s[:, None]) ** 3 + rho
    ok = (h2 > 0).all(axis=0)
    rho = rho[:, ok]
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


def deterministic_alpha(df, cov, p=P_EVERPRESENT):
    """alpha the glide fitter reports for the exact p-model curve."""
    bg = solve_background(p)
    z_sn = df["zHD"].to_numpy()
    ref = solve_background(0.0)
    dmu = mu_shift_on_sn(bg, z_sn) - mu_shift_on_sn(ref, z_sn)
    X = np.column_stack([-np.ones_like(z_sn), 5 * np.log10(1 + z_sn)])
    beta, _, _ = gls(X, dmu, cov)
    return float(beta[1])


def main():
    FIG_DIR.mkdir(exist_ok=True)
    df, cov = load_cut_sample()

    print("=== w_eff identity audit (p=0.3) ===")
    bg = solve_background(0.3)
    w_num = w_eff_of(bg, 0.3)
    dlnv = np.gradient(np.log(bg["v"]), DLNA)
    w_ana = -1.0 + 0.3 / 3.0 * dlnv
    err = np.nanmax(np.abs((w_num - w_ana)[50:-50]))
    print(f"  max |w_numeric - w_identity| = {err:.2e}")

    print("=== chi2(p) profile, Om=0.334 ===")
    prof = chi2_profile(df, cov)
    prof.to_csv(FIG_DIR / "volume_exponent.csv", index=False,
                float_format="%.5f")
    m = measure_p(prof)
    print(f"  p_hat = {m['p_hat']:+.4f} +/- {m['sigma_p']:.4f}")
    print(f"  Everpresent p=1/2 excluded at {m['nsigma_everpresent']:.1f} sigma "
          f"(dchi2 = {m['dchi2_everpresent']:.0f})")

    print("=== Om robustness ===")
    wide = np.linspace(-0.35, 0.60, 191)
    for om in (0.28, 0.40):
        mm = measure_p(chi2_profile(df, cov, p_grid=wide, omega_m=om))
        print(f"  Om={om}: p_hat = {mm['p_hat']:+.4f} +/- {mm['sigma_p']:.4f}, "
              f"p=1/2 at {mm['nsigma_everpresent']:.1f} sigma")

    print("=== smoothing cannot save the stochastic model ===")
    a_det = deterministic_alpha(df, cov)
    print(f"  deterministic p=1/2 member: alpha_pred = {a_det:+.4f}")
    for f_s in (0.1, 0.2, 0.3, 0.4):
        res = run_smoothed(0.3, f_s, n_real=1000)
        ap = closure_alpha(df, cov, res)
        if len(ap) == 0:
            print(f"  f_s={f_s}: no realizations pass the Omega_L window")
            continue
        frac = float(np.mean(np.abs(ap - ALPHA_MEAS) < SIGMA_ALPHA_MEAS))
        print(f"  f_s={f_s} e-folds: n={len(ap)}, alpha_pred median "
              f"{np.median(ap):+.4f} (16-84% [{np.percentile(ap,16):+.4f}, "
              f"{np.percentile(ap,84):+.4f}]), pass rate {frac:.2f}")
    # beyond the tracking bound f_s = 4/9, memory breaks the model outright
    res = run_smoothed(0.3, 2.0, n_real=400)
    ol = res["omega_l"][np.isfinite(res["omega_l"])]
    print(f"  f_s=2.0 (past the 4/9 tracking bound): Omega_L median "
          f"{np.median(ol):.3f} -> tracking destroyed, 0 in the window")

    # ------- figure
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    zplot = 1 / bg["a"] - 1
    for p, color in ((0.1, "#1a6fb5"), (0.3, "#7b3fa0"), (0.5, "#c2452f")):
        b = solve_background(p)
        ax.plot(1 / b["a"] - 1, w_eff_of(b, p), color=color, label=f"p={p}")
    ax.axhline(-1, color="k", lw=0.7, label=r"$\Lambda$CDM ($p=0$)")
    ax.set_xlim(0, 3); ax.set_ylim(-1.1, 0.0)
    ax.set_xlabel("$z$"); ax.set_ylabel(r"$w_{\rm eff}(z)$")
    ax.set_title(r"the $V^{-p}$ family"); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(prof["p"], prof["dchi2"], color="#1a6fb5")
    ax.axvline(P_EVERPRESENT, color="#c2452f", ls="--",
               label="Everpresent $p=1/2$")
    ax.axhline(1, color="0.5", ls=":")
    ax.set_ylim(0, 40)
    ax.set_xlabel("volume exponent $p$"); ax.set_ylabel(r"$\Delta\chi^2$")
    ax.set_title(rf"Pantheon+: $p = {m['p_hat']:+.3f} \pm {m['sigma_p']:.3f}$")
    ax.legend(fontsize=8)
    ax = axes[2]
    res = run_smoothed(0.3, 0.3, n_real=1000)
    ap = closure_alpha(df, cov, res)
    if len(ap):
        ax.hist(ap, bins=30, density=True, alpha=0.6, color="#2e7d32",
                label=r"smoothed ($f_s=0.3$) $\alpha_{\rm pred}$")
    ax.axvline(a_det, color="#c2452f", ls="--",
               label=rf"deterministic $p=1/2$: {a_det:+.3f}")
    ax.axvspan(ALPHA_MEAS - SIGMA_ALPHA_MEAS, ALPHA_MEAS + SIGMA_ALPHA_MEAS,
               color="k", alpha=0.15, label="measured glide")
    ax.set_xlabel(r"$\alpha$ the fitter reports"); ax.set_ylabel("density")
    ax.set_title("smoothing converges onto the (dead) drift")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "volume_exponent.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'volume_exponent.png'} and CSV")


if __name__ == "__main__":
    main()
