"""Phase 8: numerical verification of the OU reduction (docs/ou_reduction.md).

Three parameter-free predictions from x = S/sqrt(V) being OU(theta=1/2)
in tau = ln V:

  A. Flip law:      E[N_flips] = sum_i arccos(exp(-dtau_i/2)) / pi
  B. Mortality law: P(survival) ~ V^(-1/2)  (tail slope -1/2 in tau)
  C. Yaglom limit:  x | alive  ->  Rayleigh(1)

The integrator extends the Phase 3 model into the future (a > 1, deep
Lambda domination) with the same discretization and crunch rule.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

OM0 = 0.334
LNA0, DLNA = np.log(1e-3), 2e-3


def run_future(mu_amp, n_real, lna_end, dlna=DLNA, seed=20260719):
    """Phase 3 integrator, minimal state, extended to lna_end > 0.

    Records per-realization: tau_death (ln V at crunch; +inf if alive),
    grid flip count, final x = rho_L sqrt(V)/mu, and final tau.
    """
    rng = np.random.default_rng(seed)
    lna = np.arange(LNA0, lna_end + dlna / 2, dlna)
    a0 = np.exp(LNA0)
    v0 = (2.0 / 9.0) * a0 ** 4.5 / np.sqrt(OM0)
    S = rng.standard_normal(n_real) * np.sqrt(v0)     # exact OU stationarity
    V = np.full(n_real, v0)
    rho_l = mu_amp * S / V
    alive = np.ones(n_real, dtype=bool)
    tau_death = np.full(n_real, np.inf)
    flips = np.zeros(n_real, dtype=int)
    prev_sign = np.sign(rho_l)
    mean_dtau = np.zeros(len(lna) - 1)
    for i, ln_a in enumerate(lna):
        a = np.exp(ln_a)
        rho_m = OM0 * a ** -3
        h2 = rho_m + rho_l
        crunch = alive & (h2 <= 0)
        tau_death[crunch] = np.log(V[crunch])
        alive &= ~crunch
        h = np.sqrt(np.where(alive, h2, 1.0))
        dv = a ** 3 * (dlna / h)
        v_old = V.copy()
        S = np.where(alive, S + rng.standard_normal(n_real) * np.sqrt(dv), S)
        V = np.where(alive, V + dv, V)
        rho_l = mu_amp * S / np.maximum(V, 1e-300)
        sign = np.sign(rho_l)
        flips += alive & (sign * prev_sign < 0)
        prev_sign = np.where(alive, sign, prev_sign)
        if i < len(mean_dtau):
            if alive.any():
                mean_dtau[i] = np.mean(np.log(V[alive]) - np.log(v_old[alive]))
    x_final = np.where(alive, S / np.sqrt(V), np.nan)
    return {"alive": alive, "tau_death": tau_death, "flips": flips,
            "x_final": x_final, "tau_final": np.log(V),
            "mean_dtau": mean_dtau, "tau0": np.log(v0)}


# ------------------------------------------------------------- A: flip law
def flip_law_check(mu_amp=0.01, n_real=1000, dlnas=(4e-3, 2e-3, 1e-3)):
    """Absolute arccos-law prediction vs measurement at three resolutions."""
    rows = []
    for dlna in dlnas:
        res = run_future(mu_amp, n_real, 0.0, dlna=dlna,
                         seed=20260719 + int(1e6 * dlna))
        dtau = res["mean_dtau"]
        n_pred = float(np.sum(np.arccos(np.exp(-dtau / 2))) / np.pi)
        n_meas = float(res["flips"].mean())
        sem = float(res["flips"].std() / np.sqrt(n_real))
        rows.append({"dlna": dlna, "predicted": n_pred, "measured": n_meas,
                     "sem": sem, "pull": (n_meas - n_pred) / sem})
    return rows


# -------------------------------------------------------- B: mortality law
def mortality_check(mu_amp=0.3, n_real=400_000, lna_end=4.0):
    """Tail slope of ln P(survival) vs tau = ln V; OU predicts -1/2.

    The hazard approaches 1/2 FROM BELOW as the absorbing boundary
    b(tau) recedes to 0, so the fit uses only the last 4 tau-units.
    """
    res = run_future(mu_amp, n_real, lna_end)
    td = res["tau_death"]
    tau_hi = np.nanpercentile(res["tau_final"][res["alive"]], 50) \
        if res["alive"].any() else td[np.isfinite(td)].max()
    taus = np.linspace(td[np.isfinite(td)].min(), tau_hi, 400)
    surv = np.array([(td > t).mean() for t in taus])
    lo = tau_hi - 4.0
    sel = (taus > lo) & (surv * n_real > 30)
    slope = np.polyfit(taus[sel], np.log(surv[sel]), 1)[0]
    return {"taus": taus, "surv": surv, "slope": float(slope),
            "n_alive_end": int(res["alive"].sum()), "res": res}


# ---------------------------------------------------------- C: Yaglom limit
def yaglom_check(res):
    """Final surviving x-population vs Rayleigh(1): KS distance and moments."""
    x = res["x_final"][res["alive"]]
    x = x[np.isfinite(x) & (x > 0)]
    xs = np.sort(x)
    cdf_emp = np.arange(1, len(xs) + 1) / len(xs)
    cdf_ray = 1.0 - np.exp(-xs ** 2 / 2.0)
    ks = float(np.max(np.abs(cdf_emp - cdf_ray)))
    return {"n": len(xs), "ks": ks, "mean": float(xs.mean()),
            "mean_rayleigh": float(np.sqrt(np.pi / 2)), "x_sorted": xs}


def main():
    FIG_DIR.mkdir(exist_ok=True)

    print("=== A: Sheppard flip law (zero free parameters) ===")
    rows = flip_law_check()
    for r in rows:
        print(f"  dlna={r['dlna']}: predicted {r['predicted']:.1f}  "
              f"measured {r['measured']:.1f} +/- {r['sem']:.2f}  "
              f"(pull {r['pull']:+.1f} sigma)")

    print("=== B: mortality law, tail slope (predict -1/2) ===")
    mort = mortality_check()
    print(f"  fitted d ln P(survival)/d tau = {mort['slope']:+.4f}")
    print(f"  survivors at lna=+4: {mort['n_alive_end']} of 400000")

    print("=== C: Yaglom limit (predict Rayleigh(1)) ===")
    yag = yaglom_check(mort["res"])
    print(f"  n={yag['n']}, KS distance to Rayleigh(1): {yag['ks']:.4f}")
    print(f"  mean x = {yag['mean']:.3f} vs sqrt(pi/2) = {yag['mean_rayleigh']:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.1))
    ax = axes[0]
    dl = [r["dlna"] for r in rows]
    ax.errorbar(dl, [r["measured"] for r in rows],
                yerr=[r["sem"] for r in rows], fmt="o", color="#1a6fb5",
                label="measured", capsize=3)
    ax.plot(dl, [r["predicted"] for r in rows], "k--", marker="s", ms=4,
            label=r"$\sum \arccos(e^{-\Delta\tau/2})/\pi$")
    ax.set_xscale("log")
    ax.set_xlabel(r"grid step $\Delta \ln a$"); ax.set_ylabel("sign flips per realization")
    ax.set_title("A: Sheppard's 1899 formula, in cosmology")
    ax.legend(fontsize=8)
    ax = axes[1]
    m = mort
    ax.semilogy(m["taus"], m["surv"], color="#1a6fb5", label="measured survival")
    sel = m["surv"] > 3e-4
    t0 = m["taus"][sel][-1]
    s0 = m["surv"][sel][-1]
    tt = np.linspace(t0 - 8, t0, 50)
    ax.semilogy(tt, s0 * np.exp(-0.5 * (tt - t0)), "k--",
                label=r"slope $-\frac{1}{2}$ (OU theorem)")
    ax.set_xlabel(r"$\tau = \ln V$"); ax.set_ylabel(r"$P(\mathrm{survival})$")
    ax.set_title(rf"B: mortality $\propto V^{{-1/2}}$ (fit {m['slope']:+.3f})")
    ax.legend(fontsize=8)
    ax = axes[2]
    xs = yag["x_sorted"]
    ax.hist(xs, bins=30, density=True, alpha=0.55, color="#1a6fb5",
            label=rf"survivors at $\ln a = +4$ (n={yag['n']})")
    xg = np.linspace(0, 4.5, 200)
    ax.plot(xg, xg * np.exp(-xg ** 2 / 2), "k--", label="Rayleigh(1) (Yaglom)")
    ax.set_xlabel(r"$x = \rho_\Lambda \sqrt{V} / \mu$"); ax.set_ylabel("density")
    ax.set_title("C: the vacuum energy of surviving universes")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "ou_reduction.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'ou_reduction.png'}")


if __name__ == "__main__":
    main()
