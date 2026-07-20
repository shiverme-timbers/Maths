"""Phase 11: the retrodiction theorem and the recombination squeeze.

Two results close the light-cone Model 1 arc (docs/recombination_squeeze.md).

THEOREM R (retrodiction / forecast).  In any Everpresent-Lambda model with
dS = xi sqrt(dV), rho_L = mu S/V (any monotone volume clock, any cosmology,
no crunch-conditioning):

  R1 backward:  E[rho_L(V') | rho_L(V0)] = rho_L(V0)      for ALL V' < V0.
     Proof: S is Brownian motion in V pinned at S(0)=0, so conditioned on
     S(V0) the past is a Brownian bridge, E[S(V')|S(V0)] = S(V0) V'/V0,
     and the V' cancels against rho_L = mu S/V'.  Conditioned on its value
     today, the model's mean retrodicted history IS a cosmological
     constant -- at every past epoch.
  R2 forward:   E[rho_L(V') | rho_L(V0)] = rho_L(V0) V0/V' for V' > V0.
     (Martingale property of S.)  The expected future vacuum decays as
     1/V -- faster than the 1/sqrt(V) envelope (regression to the mean).
  R3 bridge fluctuation: Var[rho_L(V')|rho_L(V0)] = mu^2 (1/V' - 1/V0),
     i.e. std = sqrt(1 - V'/V0) x the tracking envelope mu/sqrt(V').
     In OU language (x = S/sqrt(V), tau = ln V): the deviation from the
     retrodicted constant is a Gaussian with
     Cov[dx(t1), dx(t2) | x(0)] = e^{-|t1-t2|/2} - e^{(t1+t2)/2},
     t1, t2 <= 0 (tau measured from today).

  Consequence: the model retrodicts LCDM in conditional mean, and every
  observable's deviation is a computable Gaussian functional of the
  bridge.  This is WHY a few-percent fraction of realizations mimics
  LCDM over the SN range (Phase 10's 5.3%): those are the paths hugging
  their own conditional mean.

THE SQUEEZE.  For light-cone Model 1 the boundary is constant,
b = 0.18398/mu (Phase 10, L3), and the census of universes that are
simultaneously

  (i)   alive today                S(b)      = exp(-6 lam(b) ln(1/a_st))
  (ii)  Lambda-like today          P_win(b)  = QSD_b{ x in [1.5b, 3b] }
  (iii) SN-smooth (glide pass)     P_SN(b)   ~ P(|N(0, kappa/b)| < sig_a)
  (iv)  CMB-quiet at recombination P_CMB(b)  = Doob_b{ |x| < eps b }

factorizes: corr(x_rec, x_today) = (1+z_*)^{-3} ~ 8e-10 (OU
autocorrelation over Delta-tau = 6 ln(1+z_*)), so (iv) multiplies the
late-time factors.  The two conditional laws are distinct closed forms
in the same parabolic cylinder function D_nu1 (nu1 = 2 lam(b)):

  exit law (today, no future):   QSD(x)  ~ D_nu1(x) e^{-x^2/4}
  interior law (rec, conditioned
  on surviving past AND future):  Doob(x) ~ D_nu1(x)^2

(The interior law is the Doob h-transform of the QSD, h = principal
eigenfunction; both verified against killed-OU Monte Carlo and against
the cosmological simulation below.)

Physics of (iv): the model's defining "everpresence" -- fluctuation
amplitude tracking the ambient density (L2) -- plants |rho_L| ~ rho_m/b
at recombination.  Planck bounds any such smooth component at the few-
percent level (f_EDE < 0.087 at 95% CL from the 2018 primary spectra;
generic early-DE bounds are tighter), and measures the acoustic scale
100 theta_* = 1.0411 +/- 0.0003 (0.03%).  By Theorem R the conditional
MEAN at recombination passes trivially (it is today's Lambda, ~1e-9 of
rho_m there); the conditional VARIANCE is the full stationary size.
Everpresence dies by its variance, not its mean.

Maximizing the four-factor product over the model's ONE parameter b
gives its global best case P_max -- printed below, with the acoustic-
scale shift Delta ln theta_* (measured on SN-passing survivors) as an
additional multiplicative kill that the closed form does not even need.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, solve_triangular
from scipy.special import pbdv
from scipy.stats import norm as gauss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase9 import lam_of_b                      # noqa: E402
from phase10 import (                            # noqa: E402
    A_START, ALPHA_MEAS, B_CONST, DLNA, OM0, SIGMA_ALPHA_MEAS,
    qsd_density, run_lightcone)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

Z_STAR = 1089.9                    # Planck 2018 baseline last scattering
SIG_THETA_REL = 0.0003 / 1.0411    # 100 theta_* = 1.0411 +/- 0.0003
EPS_GRID = (0.02, 0.05, 0.10)      # tolerated |rho_L|/rho_m at z_*
OL_WIN = (0.60, 0.75)              # "Lambda-like today" window (Phase 10)
LNA_REC = np.log(1.0 / (1.0 + Z_STAR))
B_EFF_SHIFT = 0.5826 * np.sqrt(6 * DLNA)   # BGK discrete-monitor shift

_lam_cache = {}


def lam(b):
    if b not in _lam_cache:
        _lam_cache[b] = lam_of_b(b)
    return _lam_cache[b]


# --------------------------------------------------- closed-form factors
def doob_density(b, x):
    """Interior-time law of the killed OU conditioned on surviving both
    past and future (Doob h-transform of the stationary killed process):
    p(x) ~ [e^{x^2/4} D_nu1(x)]^2 e^{-x^2/2} = D_nu1(x)^2 on x > -b."""
    nu1 = 2 * lam(b)
    d = pbdv(nu1, x)[0]
    p = np.where(x > -b, d * d, 0.0)
    p = np.clip(p, 0.0, None)
    return p / np.trapezoid(p, x)


def p_cmb(b, eps):
    """Doob_b probability that |x| < eps*b (CMB-quiet at recombination)."""
    nu1 = 2 * lam(b)
    xg = np.linspace(-b, max(8.0, b + 6.0), 6000)
    w = np.where(xg > -b, pbdv(nu1, xg)[0] ** 2, 0.0)
    norm_ = np.trapezoid(w, xg)
    sub = np.linspace(-min(eps * b, b - 1e-12), eps * b, 800)
    return float(np.trapezoid(pbdv(nu1, sub)[0] ** 2, sub) / norm_)


def p_window(b, window=OL_WIN):
    """QSD (exit-law) probability that Omega_L today is in the window:
    Omega_L = x/(x+b)  =>  x in [b w/(1-w)] over the window."""
    xg = np.linspace(-b + 1e-9, max(10.0, 4 * b), 8000)
    q = qsd_density(b, xg)
    lo, hi = b * window[0] / (1 - window[0]), b * window[1] / (1 - window[1])
    return float(np.trapezoid(q * ((xg > lo) & (xg < hi)), xg))


def survival_mf(b):
    """Mean-field survival a_start -> 1: exp(-6 lam(b) ln(1/a_start))."""
    return float(np.exp(-6 * lam(b) * np.log(1 / A_START)))


def sn_bridge_kappa(df, cov, omega_m=OM0, n_grid=400, z_pad=0.15):
    """Linearized bridge -> glide projection.  Returns kappa with
    sigma(alpha_hat) = kappa / b: the fitted-glide scatter induced by the
    OU bridge fluctuation delta rho_L(z) = rho_m(z) dx(z) / b about the
    retrodicted constant (Theorem R3), pushed through the exact Phase 1
    GLS weights.  Killing and log-nonlinearity ignored (checked against
    the Monte Carlo in main)."""
    z_sn = df["zHD"].to_numpy()
    z_max = z_sn.max() + z_pad
    z_g = np.linspace(0.0, z_max, n_grid)
    tau = -6.0 * np.log1p(z_g)                       # tau - tau_0 <= 0
    sig_x = (np.exp(-np.abs(tau[:, None] - tau[None, :]) / 2)
             - np.exp((tau[:, None] + tau[None, :]) / 2))
    rho_m = omega_m * (1 + z_g) ** 3
    h_ref = np.sqrt(rho_m + (1 - omega_m))
    s = -rho_m / (2 * h_ref ** 3)                    # d(1/H) per unit dx/b
    # cumulative-trapezoid weight matrix: dD_i = sum_a C[i,a] s_a dx_a
    C = np.zeros((n_grid, n_grid))
    dz = np.diff(z_g)
    for i in range(1, n_grid):
        C[i, :i] += 0.5 * dz[:i]
        C[i, 1:i + 1] += 0.5 * dz[:i]
    d_ref = np.concatenate([[0.0], np.cumsum(0.5 * (1 / h_ref[1:]
                                                    + 1 / h_ref[:-1]) * dz)])
    G = C * s[None, :]                               # dD rows on the grid
    # interpolate dD rows to SN redshifts, divide by D_ref(z_sn)
    d_sn = np.interp(z_sn, z_g, d_ref)
    M = np.empty((len(z_sn), n_grid))
    for a in range(n_grid):
        M[:, a] = np.interp(z_sn, z_g, G[:, a])
    M *= (5.0 / np.log(10.0)) / d_sn[:, None]
    X = np.column_stack([-np.ones_like(z_sn), 5 * np.log10(1 + z_sn)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    P = np.linalg.inv(Xw.T @ Xw)
    Mw = solve_triangular(L, M, lower=True)
    avec = (P @ (Xw.T @ Mw))[1]
    var = float(avec @ sig_x @ avec)
    return np.sqrt(max(var, 0.0))


def p_sn_bridge(b, kappa):
    sig = kappa / b
    return float(gauss.cdf((ALPHA_MEAS + SIGMA_ALPHA_MEAS) / sig)
                 - gauss.cdf((ALPHA_MEAS - SIGMA_ALPHA_MEAS) / sig))


def census_table(bs, kappa, eps_grid=EPS_GRID):
    rows = []
    for b in bs:
        row = {"b": b, "mu": B_CONST / b, "S": survival_mf(b),
               "P_win": p_window(b), "P_SN": p_sn_bridge(b, kappa)}
        for eps in eps_grid:
            row[f"P_CMB_{eps}"] = p_cmb(b, eps)
            row[f"P_{eps}"] = (row["S"] * row["P_win"] * row["P_SN"]
                               * row[f"P_CMB_{eps}"])
        rows.append(row)
    return rows


# ------------------------------------------------ Theorem R Monte Carlo
def theorem_r_mc(n=300_000, n_steps=200, v0=1.0, v_end=4.0, s_bin=(0.8, 1.2),
                 seed=11):
    """Brownian motion S in V; condition on S(V0) in a bin; verify the
    backward constancy (R1) and the forward 1/V decay (R2) of
    E[rho_L | rho_L(V0)].  Returns (v_grid, measured mean rho_L,
    predicted mean rho_L, n_selected); mu = 1 units."""
    rng = np.random.default_rng(seed)
    v = np.linspace(0.0, v_end, n_steps + 1)
    dS = rng.standard_normal((n_steps, n)) * np.sqrt(np.diff(v))[:, None]
    S = np.vstack([np.zeros(n), np.cumsum(dS, axis=0)])
    i0 = int(np.argmin(np.abs(v - v0)))
    sel = (S[i0] > s_bin[0]) & (S[i0] < s_bin[1])
    s0 = S[i0, sel].mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = S[:, sel] / v[:, None]
    meas = rho[1:].mean(axis=1)
    pred = np.where(v[1:] <= v[i0], s0 / v[i0], s0 / v[1:])
    return v[1:], meas, pred, int(sel.sum())


# ------------------------------- killed-OU laws: exit (QSD) vs interior
def killed_ou_laws(b, n=200_000, tau_span=24.0, dtau=0.004, seed=12):
    """Euler killed OU from the stationary law; returns x at an interior
    time (tau_span/2) and at the final time, among eventual survivors /
    survivors-to-date, for comparison with Doob(D^2) and QSD."""
    rng = np.random.default_rng(seed)
    n_steps = int(tau_span / dtau)
    i_mid = n_steps // 2
    x = rng.standard_normal(n)
    alive = x > -b
    x_mid = None
    for i in range(n_steps):
        x = np.where(alive,
                     x - 0.5 * x * dtau
                     + rng.standard_normal(n) * np.sqrt(dtau), x)
        alive &= x > -b
        if i == i_mid:
            x_mid = x.copy()
    return x_mid[alive], x[alive], alive.mean()


def ks_against(xs, xg, pdf):
    cdf = np.cumsum(pdf) * (xg[1] - xg[0])
    cdf /= cdf[-1]
    xs = np.sort(xs)
    return float(np.max(np.abs(np.arange(1, len(xs) + 1) / len(xs)
                               - np.interp(xs, xg, cdf))))


# -------------------------------------------- cosmological MC (3 passes)
def glide_alpha_with_indices(res, keep, df, cov):
    """Phase 6c/10 glide pushforward, returning (alpha_pred, local_idx)
    where local_idx maps each alpha back into `keep`."""
    z_grid = 1.0 / np.exp(res["lna_fit"]) - 1.0
    order = np.argsort(z_grid)
    z_s = z_grid[order]
    rho = res["hist"][order]
    idx = np.arange(len(keep))
    h2 = OM0 * (1 + z_s[:, None]) ** 3 + rho
    good = (h2 > 0).all(axis=0)
    rho, idx = rho[:, good], idx[good]
    if rho.shape[1] == 0:
        return np.array([]), idx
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
        5 * np.log10(np.interp(z_sn, z_s, I_r[:, j])
                     / np.interp(z_sn, z_s, I_0))
        for j in range(I_r.shape[1])])
    X = np.column_stack([-np.ones_like(z_sn), 5 * np.log10(1 + z_sn)])
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    pc = np.linalg.inv(Xw.T @ Xw)
    Rw = solve_triangular(L, dmu, lower=True)
    return (pc @ (Xw.T @ Rw))[1], idx


def theta_shift(lna_fit, hist, df, cov, omega_m=OM0):
    """Acoustic-scale shape shift Delta ln theta_* per realization.

    Conservative design: r_s is granted UNPERTURBED (model-favorable;
    the covered pre-recombination jitter would only add scatter).  The
    overall distance scale is calibrated on the SN range exactly as an
    observer would (offset-only GLS with the full Pantheon+ covariance),
    so only the SHAPE inconsistency between the SN range and z_* counts:
    Delta ln theta_* = -[ln(D_mod/D_ref)(z_*) + (ln10/5) c_hat]."""
    z_grid = 1.0 / np.exp(lna_fit) - 1.0
    order = np.argsort(z_grid)
    z_s = z_grid[order]
    rho = hist[order]
    assert z_s[-1] > Z_STAR, "history must reach recombination"
    h2 = omega_m * (1 + z_s[:, None]) ** 3 + rho
    good = (h2 > 0).all(axis=0)     # cf. Phase 6c: one-step-from-crunch
    h2 = h2[:, good]
    if not good.all():
        print(f"  [theta_shift] dropped {int((~good).sum())} "
              f"near-crunch column(s)")
    h_real = np.sqrt(h2)
    h_ref = np.sqrt(omega_m * (1 + z_s) ** 3 + (1 - omega_m))
    dz = np.diff(z_s)

    def ci(ih):
        seg = 0.5 * (ih[1:] + ih[:-1]) * (dz if ih.ndim == 1 else dz[:, None])
        return np.concatenate([np.zeros((1,) + ih.shape[1:]),
                               np.cumsum(seg, axis=0)])

    I_r, I_0 = ci(1.0 / h_real), ci(1.0 / h_ref)
    d_star_mod = np.array([np.interp(Z_STAR, z_s, I_r[:, j])
                           for j in range(I_r.shape[1])])
    d_star_ref = np.interp(Z_STAR, z_s, I_0)
    z_sn = df["zHD"].to_numpy()
    dmu = np.column_stack([
        5 * np.log10(np.interp(z_sn, z_s, I_r[:, j])
                     / np.interp(z_sn, z_s, I_0))
        for j in range(I_r.shape[1])])
    X0 = -np.ones((len(z_sn), 1))
    L, _ = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X0, lower=True)
    Rw = solve_triangular(L, dmu, lower=True)
    c_hat = (Xw.T @ Rw)[0] / (Xw.T @ Xw).item()
    return -(np.log(d_star_mod / d_star_ref)
             + (np.log(10.0) / 5.0) * c_hat)


def cosmological_census(mu=0.10, n=400_000, df=None, cov=None):
    """Three identical-RNG passes: snapshots -> SN glide -> theta_*."""
    b = B_CONST / mu
    b_eff = b + B_EFF_SHIFT
    out = {"b": b, "mu": mu, "n": n}
    resA = run_lightcone(mu, n, snapshot_lna=(LNA_REC,))
    alive = resA["alive"]
    x_rec = resA["x_snap"][0]
    x_fin = resA["x_final"]
    ol = resA["omega_l"]
    out["p_alive"] = float(alive.mean())
    window = alive & np.isfinite(ol) & (ol > OL_WIN[0]) & (ol < OL_WIN[1])
    keep = np.flatnonzero(window)
    out["p_window"] = float(window.sum()) / max(int(alive.sum()), 1)
    # laws and decorrelation among survivors
    xg = np.linspace(-b_eff + 1e-6, 10, 3000)
    out["ks_rec_doob"] = ks_against(x_rec[alive], xg, doob_density(b_eff, xg))
    out["ks_rec_qsd"] = ks_against(x_rec[alive], xg, qsd_density(b_eff, xg))
    out["ks_fin_qsd"] = ks_against(x_fin[alive], xg, qsd_density(b_eff, xg))
    xa, xr = x_fin[alive], x_rec[alive]
    out["corr_rec_today"] = float(np.corrcoef(xa, xr)[0, 1])
    out["n_alive"] = int(alive.sum())
    out["x_rec_alive"] = xr
    f_rec = x_rec / b
    out["f_rec_alive"] = {eps: float((np.abs(f_rec[alive]) < eps).mean())
                          for eps in EPS_GRID}
    # pass B: glide on the viable window
    resB = run_lightcone(mu, n, keep_history_for=keep)
    alpha, idx = glide_alpha_with_indices(resB, keep, df, cov)
    sn_local = np.abs(alpha - ALPHA_MEAS) < SIGMA_ALPHA_MEAS
    passers = keep[idx][sn_local]
    out["n_window"], out["n_sn"] = len(keep), int(sn_local.sum())
    out["p_sn_window"] = out["n_sn"] / max(len(keep), 1)
    out["f_rec_pass"] = {eps: float((np.abs(f_rec[passers]) < eps).mean())
                         if len(passers) else np.nan for eps in EPS_GRID}
    out["joint_counts"] = {eps: int((np.abs(f_rec[passers]) < eps).sum())
                           for eps in EPS_GRID}
    # pass C: theta_* on the SN passers
    if len(passers):
        resC = run_lightcone(mu, n, keep_history_for=passers,
                             history_lna_start=np.log(A_START))
        dlnth = theta_shift(resC["lna_fit"], resC["hist"], df, cov)
        out["dlnth"] = dlnth
        out["theta_pass_1s"] = float((np.abs(dlnth) < SIG_THETA_REL).mean())
        out["theta_pass_10s"] = float(
            (np.abs(dlnth) < 10 * SIG_THETA_REL).mean())
        out["theta_med"] = float(np.median(np.abs(dlnth)))
        if len(dlnth) == len(passers):
            out["joint_all_10s"] = {
                eps: int(((np.abs(f_rec[passers]) < eps)
                          & (np.abs(dlnth) < 10 * SIG_THETA_REL)).sum())
                for eps in EPS_GRID}
            out["joint_all_1s"] = {
                eps: int(((np.abs(f_rec[passers]) < eps)
                          & (np.abs(dlnth) < SIG_THETA_REL)).sum())
                for eps in EPS_GRID}
    else:
        out["dlnth"] = np.array([])
    out["passers"] = passers
    out["alpha"] = alpha
    out["f_rec_of_passers"] = f_rec[passers]
    return out


def interior_law_feedback_check(mus=(0.10, 0.15), n=400_000):
    """The self-moat feedback fattens the near-boundary population, so
    the interior law at recombination drifts from the mean-field Doob
    D^2 toward the QSD as feedback strengthens (mu decreases).  Report
    the KS pair at two couplings."""
    rows = []
    for mu in mus:
        b_eff = B_CONST / mu + B_EFF_SHIFT
        res = run_lightcone(mu, n, snapshot_lna=(LNA_REC,))
        alive = res["alive"]
        xr = res["x_snap"][0][alive]
        xg = np.linspace(-b_eff + 1e-6, 10, 3000)
        rows.append((mu, int(alive.sum()),
                     ks_against(xr, xg, doob_density(b_eff, xg)),
                     ks_against(xr, xg, qsd_density(b_eff, xg))))
    return rows


def main():
    FIG_DIR.mkdir(exist_ok=True)
    from data_io import load_cut_sample
    df, cov = load_cut_sample()

    print("=== Theorem R: retrodiction/forecast (Brownian-bridge MC) ===")
    v, meas, pred, nsel = theorem_r_mc()
    back = v <= 1.0
    err_b = np.max(np.abs(meas[back] / pred[back] - 1))
    err_f = np.max(np.abs(meas[~back] / pred[~back] - 1))
    print(f"  n_cond = {nsel}; backward max |meas/pred - 1| = {err_b:.3f} "
          f"(constant retrodiction), forward = {err_f:.3f} (1/V forecast)")

    print("=== killed-OU laws: interior = Doob D^2, exit = QSD ===")
    x_mid, x_fin, _ = killed_ou_laws(1.84)
    xg = np.linspace(-1.84 + 1e-6, 10, 3000)
    print(f"  interior: KS vs D^2 = "
          f"{ks_against(x_mid, xg, doob_density(1.84, xg)):.4f}  "
          f"(vs QSD = {ks_against(x_mid, xg, qsd_density(1.84, xg)):.4f})")
    print(f"  exit:     KS vs QSD = "
          f"{ks_against(x_fin, xg, qsd_density(1.84, xg)):.4f}  "
          f"(vs D^2 = {ks_against(x_fin, xg, doob_density(1.84, xg)):.4f})")

    print("=== SN bridge width (linearized Theorem R3 + Phase 1 GLS) ===")
    kappa = sn_bridge_kappa(df, cov)
    print(f"  kappa = {kappa:.4f}; sigma_alpha(b=1.84) = {kappa/1.84:.4f}; "
          f"P_SN(b=1.84) = {p_sn_bridge(1.84, kappa):.4f}")

    print("=== closed-form census over the model's one parameter ===")
    bs = np.concatenate([np.linspace(0.3, 3.0, 28),
                         np.linspace(3.2, 6.0, 15)])
    rows = census_table(bs, kappa)
    lines = ["b,mu,S,P_win,P_SN," + ",".join(
        f"P_CMB_{e},P_total_{e}" for e in EPS_GRID)]
    for r in rows:
        lines.append(f"{r['b']:.3f},{r['mu']:.4f},{r['S']:.3e},"
                     f"{r['P_win']:.3e},{r['P_SN']:.3e}," + ",".join(
                         f"{r[f'P_CMB_{e}']:.3e},{r[f'P_{e}']:.3e}"
                         for e in EPS_GRID))
    (FIG_DIR / "recombination_squeeze.csv").write_text("\n".join(lines))
    for eps in EPS_GRID:
        best = max(rows, key=lambda r: r[f"P_{eps}"])
        print(f"  eps = {eps:.2f}: P_max = {best[f'P_{eps}']:.2e} at "
              f"b* = {best['b']:.2f} (mu* = {best['mu']:.3f}) "
              f"[S {best['S']:.1e} x P_win {best['P_win']:.1e} x "
              f"P_SN {best['P_SN']:.1e} x P_CMB {best[f'P_CMB_{eps}']:.1e}]")

    print("=== cosmological MC census (mu = 0.10, 400k realizations) ===")
    cen = cosmological_census(0.10, 400_000, df, cov)
    print(f"  P(alive) = {cen['p_alive']:.3f}; "
          f"P(window|alive) = {cen['p_window']:.4f}; "
          f"P(SN|window) = {cen['p_sn_window']:.4f} "
          f"({cen['n_sn']}/{cen['n_window']})")
    print(f"  corr(x_rec, x_today | alive) = {cen['corr_rec_today']:+.4f} "
          f"(theory (1+z_*)^-3 = {(1+Z_STAR)**-3:.1e}; "
          f"n = {cen['n_alive']})")
    print(f"  x_rec | alive:  KS vs Doob D^2 = {cen['ks_rec_doob']:.4f}  "
          f"vs QSD = {cen['ks_rec_qsd']:.4f}   "
          f"(x_today: KS vs QSD = {cen['ks_fin_qsd']:.4f})")
    for eps in EPS_GRID:
        print(f"  eps = {eps:.2f}: P(|f_rec|<eps | alive) = "
              f"{cen['f_rec_alive'][eps]:.4f} (Doob closed form "
              f"{p_cmb(cen['b'] + B_EFF_SHIFT, eps):.4f}); joint SN+CMB "
              f"count = {cen['joint_counts'][eps]}"
              f"/{cen['n']}")
    if len(cen["dlnth"]):
        d = cen["dlnth"]
        print(f"  theta_*: median |Delta ln theta_*| = {cen['theta_med']:.4f}"
              f" ({cen['theta_med']/SIG_THETA_REL:.0f} sigma_Planck); "
              f"P(<1 sigma) = {cen['theta_pass_1s']:.3f}, "
              f"P(<10 sigma) = {cen['theta_pass_10s']:.3f} "
              f"(n = {len(d)})")
        if "joint_all_10s" in cen:
            print("  joint (window ^ SN ^ CMB ^ theta<10sigma) counts / "
                  f"{cen['n']}: " + ", ".join(
                      f"eps={eps}: {cen['joint_all_10s'][eps]}"
                      for eps in EPS_GRID)
                  + "  [theta<1sigma: " + ", ".join(
                      f"{cen['joint_all_1s'][eps]}" for eps in EPS_GRID)
                  + "]")
        # per-passer table for reproducibility
        tab = ["global_idx,alpha_pred,f_rec,dln_theta"]
        al = cen["alpha"][np.abs(cen["alpha"] - ALPHA_MEAS)
                          < SIGMA_ALPHA_MEAS] \
            if len(cen["alpha"]) else np.array([])
        if len(d) == len(cen["passers"]) and len(al) == len(d):
            for g, a, f, t in zip(cen["passers"], al,
                                  cen["f_rec_of_passers"], d):
                tab.append(f"{g},{a:.5f},{f:+.5f},{t:+.6f}")
            (FIG_DIR / "squeeze_passers.csv").write_text("\n".join(tab))
            print(f"  wrote {FIG_DIR / 'squeeze_passers.csv'} "
                  f"(n = {len(d)})")

    print("=== interior law vs feedback strength ===")
    for mu, n_alive, ks_d, ks_q in interior_law_feedback_check():
        lean = "Doob" if ks_d < ks_q else "QSD"
        print(f"  mu = {mu}: n_alive = {n_alive}; KS(Doob D^2) = {ks_d:.4f},"
              f" KS(QSD) = {ks_q:.4f}  -> leans {lean}")

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    for eps, color in zip(EPS_GRID, ("#c2452f", "#7b3fa0", "#1a6fb5")):
        p = np.array([r[f"P_{eps}"] for r in rows])
        ax.semilogy(bs, p, color=color, lw=1.5,
                    label=rf"$\varepsilon={eps}$")
        i = int(np.argmax(p))
        ax.plot(bs[i], p[i], "o", color=color, ms=5)
    ax.set_xlabel(r"$b = 0.184/\mu$")
    ax.set_ylabel(r"$P(\mathrm{alive}\wedge\Lambda\mathrm{-like}"
                  r"\wedge\mathrm{SN}\wedge\mathrm{CMB})$")
    ax.set_title("the recombination squeeze: best case vs $b$")
    ax.legend(fontsize=8)
    ax = axes[1]
    b_eff = cen["b"] + B_EFF_SHIFT
    xg = np.linspace(-b_eff + 1e-6, 8, 1500)
    xr = cen["x_rec_alive"]
    ax.hist(xr[xr < 8], bins=80, density=True,
            alpha=0.5, color="#1a6fb5",
            label=rf"survivors at $z_*$ (n={cen['n_alive']})")
    ax.axvline(-b_eff, color="#c2452f", lw=1.0, ls=":",
               label=r"mean-field boundary $-b$ (self-moat"
                     "\n"
                     r"survivors live below it)")
    ax.plot(xg, doob_density(b_eff, xg), "k-", lw=1.5,
            label=r"Doob $D_{\nu_1}^2$ (interior)")
    ax.plot(xg, qsd_density(b_eff, xg), "k--", lw=1.2,
            label=r"QSD $D_{\nu_1}e^{-x^2/4}$ (exit)")
    ax.set_xlabel(r"$x$ at recombination")
    ax.set_ylabel("density")
    ax.set_title("two conditional laws, one Weber function")
    ax.legend(fontsize=8)
    ax = axes[2]
    if len(cen["dlnth"]):
        d = np.abs(cen["dlnth"])
        ax.hist(np.log10(np.clip(d, 1e-6, None)), bins=30, alpha=0.6,
                color="#2e7d32",
                label=rf"SN-passing universes (n={len(d)})")
    ax.axvline(np.log10(SIG_THETA_REL), color="k", lw=1.2,
               label=r"Planck $1\sigma$ (3e-4)")
    ax.axvline(np.log10(10 * SIG_THETA_REL), color="k", lw=1.2, ls="--",
               label=r"$10\sigma$")
    ax.set_xlabel(r"$\log_{10}|\Delta\ln\theta_*|$")
    ax.set_ylabel("count")
    ax.set_title(r"acoustic-scale shape shift of SN passers")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "recombination_squeeze.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'recombination_squeeze.png'}")


if __name__ == "__main__":
    main()
