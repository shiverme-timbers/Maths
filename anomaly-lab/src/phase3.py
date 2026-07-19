"""Phase 3: Everpresent-Lambda stochastic Friedmann integrator vs DESI.

Model (causal-set-inspired, Ahmed-Dodelson-Greene-Sorkin type):
    H^2 = rho_m + rho_L          (units 8*pi*G/3 = 1, a_today = 1,
                                  rho_m = Om0 a^-3 with Om0 = 0.334,
                                  so the LCDM reference has H0 ~ 1)
    rho_L = mu_amp * S / V       V = 4-volume = int a^3 dt
    dS = xi sqrt(dV), xi ~ N(0,1)  (Poisson shot noise of the 4-volume)

Integrated on a fixed ln(a) grid from a=1e-3 to 1; dt = dln(a)/H.
All realizations for a given mu_amp evolve vectorized in one sweep.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM0 = 0.334
LNA_START, DLNA = np.log(1e-3), 2e-3
N_REAL = 1000
MU_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
Z_FIT_MAX = 3.0          # (w0, wa) fitted over 0 < z < 3
SEED = 20260719

# DESI comparison bands (1-sigma boxes; see RESULTS.md for provenance)
BAND_SPEC = {"w0": (-0.75, 0.10), "wa": (-0.86, 0.40)}      # task spec
BAND_DR2PP = {"w0": (-0.838, 0.055), "wa": (-0.62, 0.22)}   # DR2+CMB+Pantheon+


def run_realizations(mu_amp, n_real=N_REAL, seed=SEED):
    """Evolve n_real universes; return dict of results.

    Crunch guard: a realization with rho_m + rho_L <= 0 (H^2 < 0) is
    frozen and flagged; it is excluded from Omega_L / w statistics.
    """
    rng = np.random.default_rng(seed + int(1e6 * mu_amp))
    lna = np.arange(LNA_START, 0.0 + DLNA / 2, DLNA)
    n_step = len(lna)
    i_zfit = np.searchsorted(lna, np.log(1.0 / (1.0 + Z_FIT_MAX)))

    # Seed the walk with the pre-history from a=0 to a_start: without this,
    # rho_L at the first step is ~ mu/sqrt(dV_first), a pure resolution
    # artifact (the continuum S/V is singular at V=0).  In the matter era
    # V(a) = (2/9) a^{9/2} / sqrt(Om0), and S accumulated over that
    # 4-volume is Gaussian with variance V.
    a_start = np.exp(LNA_START)
    V0 = (2.0 / 9.0) * a_start ** 4.5 / np.sqrt(OM0)
    S = rng.standard_normal(n_real) * np.sqrt(V0)
    V = np.full(n_real, V0)
    rho_l = mu_amp * S / V
    alive = np.ones(n_real, dtype=bool)
    flips = np.zeros(n_real, dtype=int)
    prev_sign = np.zeros(n_real)
    hist = np.zeros((n_step - i_zfit, n_real))   # rho_L history for z < 3

    for i, ln_a in enumerate(lna):
        a = np.exp(ln_a)
        rho_m = OM0 * a ** -3
        h2 = rho_m + rho_l
        crunch = alive & (h2 <= 0)
        alive &= ~crunch
        h = np.sqrt(np.where(alive, h2, 1.0))
        dt = DLNA / h
        dv = a ** 3 * dt
        xi = rng.standard_normal(n_real)
        S = np.where(alive, S + xi * np.sqrt(dv), S)
        V = np.where(alive, V + dv, V)
        rho_l = np.where(V > 0, mu_amp * S / np.maximum(V, 1e-300), 0.0)
        sign = np.sign(rho_l)
        flips += alive & (sign * prev_sign < 0)
        prev_sign = np.where(alive, sign, prev_sign)
        if i >= i_zfit:
            hist[i - i_zfit] = rho_l

    omega_l = np.where(alive, rho_l / (OM0 + rho_l), np.nan)
    return {"lna_fit": lna[i_zfit:], "rho_l_hist": hist, "alive": alive,
            "omega_l": omega_l, "flips": flips, "n_crunch": int((~alive).sum())}


def fit_w0wa(res, min_coverage=0.5):
    """Per-realization least-squares (w0, wa) from w_eff(a) over z < 3.

    w_eff = -1 - (1/3) dln|rho_L|/dln a  (centered differences), masked
    within 3 grid steps of any sign flip of rho_L, fitted against
    w(a) = w0 + wa (1 - a).  Realizations with < min_coverage usable
    points (or crunched) return NaN.
    """
    lna = res["lna_fit"]
    hist = res["rho_l_hist"]
    a = np.exp(lna)
    dlnrho = np.full_like(hist, np.nan)
    dlnrho[1:-1] = (np.log(np.abs(hist[2:])) - np.log(np.abs(hist[:-2]))) / (2 * DLNA)
    w = -1.0 - dlnrho / 3.0
    # mask near sign flips (and exact zeros): mark both rows adjacent to a
    # flip, then dilate the mask by 3 grid steps in each direction
    sign_change = np.sign(hist[1:]) != np.sign(hist[:-1])
    base = np.zeros_like(hist, dtype=bool)
    base[:-1] |= sign_change
    base[1:] |= sign_change
    flip = base.copy()
    for off in range(1, 4):
        flip[off:] |= base[:-off]
        flip[:-off] |= base[off:]
    w[flip | (hist == 0)] = np.nan

    n_real = hist.shape[1]
    w0 = np.full(n_real, np.nan)
    wa = np.full(n_real, np.nan)
    X = np.column_stack([np.ones_like(a), 1.0 - a])
    for j in range(n_real):
        if not res["alive"][j]:
            continue
        ok = np.isfinite(w[:, j])
        if ok.sum() < min_coverage * len(a):
            continue
        coef, *_ = np.linalg.lstsq(X[ok], w[ok, j], rcond=None)
        w0[j], wa[j] = coef
    return w0, wa


def in_band(w0, wa, band):
    ok = np.isfinite(w0) & np.isfinite(wa)
    hit = (np.abs(w0 - band["w0"][0]) < band["w0"][1]) & \
          (np.abs(wa - band["wa"][0]) < band["wa"][1])
    return float((ok & hit).sum()) / max(int(ok.sum()), 1), int(ok.sum())


def main():
    FIG_DIR.mkdir(exist_ok=True)
    rows = []
    example = None
    for mu in MU_GRID:
        res = run_realizations(mu)
        w0, wa = fit_w0wa(res)
        f_spec, n_ok = in_band(w0, wa, BAND_SPEC)
        f_dr2, _ = in_band(w0, wa, BAND_DR2PP)
        ol = res["omega_l"][np.isfinite(res["omega_l"])]
        rows.append({
            "mu_amp": mu,
            "n_crunch": res["n_crunch"],
            "omega_l_p16": np.percentile(ol, 16),
            "omega_l_med": np.percentile(ol, 50),
            "omega_l_p84": np.percentile(ol, 84),
            "frac_omega_l_0.3_0.95": float(((ol > 0.3) & (ol < 0.95)).mean()),
            "mean_flips_total": float(res["flips"].mean()),
            "sign_change_z3_to_now": float((np.abs(np.sign(res["rho_l_hist"][0])
                                    - np.sign(res["rho_l_hist"][-1])) > 0).mean()),
            "n_w0wa_fit": n_ok,
            "w0_med": np.nanmedian(w0), "wa_med": np.nanmedian(wa),
            "frac_in_spec_band": f_spec, "frac_in_dr2pp_band": f_dr2,
        })
        if mu == 0.3:
            example = (res, w0, wa)
    table = pd.DataFrame(rows)
    table.to_csv(FIG_DIR / "everpresent_lambda.csv", index=False,
                 float_format="%.4f")
    print(table.to_string(index=False))

    # ---- figures ----
    res, w0, wa = example
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    ax = axes[0]
    a = np.exp(res["lna_fit"])
    for j in range(6):
        ax.plot(a, res["rho_l_hist"][:, j], lw=1)
    ax.plot(a, OM0 * a ** -3.0, "k--", lw=1, label=r"$\rho_m$")
    ax.axhline(0, color="0.6", lw=0.5)
    ax.set_xlabel("scale factor $a$"); ax.set_ylabel(r"$\rho_\Lambda$")
    ax.set_title(rf"sample trajectories, $\mu={0.3}$")
    ax.set_ylim(-3, 8); ax.legend(fontsize=8)

    ax = axes[1]
    data = [run_realizations(mu)["omega_l"] for mu in MU_GRID]
    data = [d[np.isfinite(d)] for d in data]
    ax.violinplot(data, positions=range(len(MU_GRID)), showmedians=True)
    ax.axhline(0.685, color="#c2452f", ls="--", lw=1, label=r"observed $\Omega_\Lambda \approx 0.69$")
    ax.set_xticks(range(len(MU_GRID)), [str(m) for m in MU_GRID])
    ax.set_xlabel(r"noise amplitude $\mu$"); ax.set_ylabel(r"$\Omega_\Lambda$ today")
    ax.set_ylim(-1.5, 1.1); ax.legend(fontsize=8)

    ax = axes[2]
    ok = np.isfinite(w0)
    ax.scatter(w0[ok], wa[ok], s=4, alpha=0.3, color="#1a6fb5",
               label=rf"realizations ($\mu=0.3$, N={ok.sum()})")
    for band, color, lbl in ((BAND_SPEC, "#c2452f", "spec band"),
                             (BAND_DR2PP, "#2e7d32", "DR2+CMB+Pantheon+")):
        (c0, e0), (c1, e1) = band["w0"], band["wa"]
        ax.add_patch(plt.Rectangle((c0 - e0, c1 - e1), 2 * e0, 2 * e1,
                                   fill=False, edgecolor=color, lw=1.5, label=lbl))
    ax.plot(-1, 0, "k*", ms=10, label=r"$\Lambda$CDM")
    ax.set_xlim(-2.5, 0.5); ax.set_ylim(-4, 4)
    ax.set_xlabel(r"$w_0$"); ax.set_ylabel(r"$w_a$"); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "everpresent_lambda.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'everpresent_lambda.csv'} and .png")


if __name__ == "__main__":
    main()
