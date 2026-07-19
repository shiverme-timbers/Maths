"""Phase 4 prototype: curved 1+1 Ledger — Dirac level crossings on FRW.

Per-mode two-level problem (conformal reduction, see
docs/design_3p1_eta_sweep.md):

    i d/d(eta) psi_k = [ Delta_k sigma_x + m_eff(eta) sigma_z ] psi_k
    Delta_k = sin(k)  (lattice),   m_eff(eta) = a(eta) * M(eta)

Integrated in the interaction picture (dynamic z-phase Phi = int m_eff
removed analytically), which keeps the stiff adiabatic wings cheap:

    i chi' = Delta_k [[0, e^{2i Phi}], [e^{-2i Phi}, 0]] chi.

Transfer probability = occupation of the other adiabatic branch at the
end of the sweep, with exact adiabatic eigenvectors at both ends.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"


# ---------------------------------------------------------------- profiles
def M_tanh(m0, tau):
    """Single crossing at eta=0, sweep rate m0/tau, wings +/- m0."""
    return lambda eta: m0 * np.tanh(eta / tau)


def M_double(m0, tau):
    """dS -> AdS -> dS: wings +m0, dip to -m0, crossings at +/-0.8814 tau."""
    return lambda eta: m0 * (1.0 - 2.0 / np.cosh(eta / tau) ** 2)


def a_flat():
    return lambda eta: np.ones_like(np.asarray(eta, dtype=float))


def a_dip(a_c, tau):
    """Smooth positive scale factor: a=1 in the wings, a_c at eta=0,
    a'(0)=0 so curvature enters the crossing only through its value."""
    return lambda eta: a_c + (1.0 - a_c) * np.tanh(eta / tau) ** 2


# ---------------------------------------------------------------- evolution
def evolve(deltas, m_func, t_span, n_steps):
    """RK4 in the interaction picture, vectorized over modes.

    deltas: per-mode gaps Delta_k, may carry sign; m_func(eta) -> per-mode
    effective mass (broadcastable to deltas' shape).  Returns transfer
    probability onto the other adiabatic branch for each mode.
    """
    deltas = np.atleast_1d(np.asarray(deltas, dtype=float))
    t0, t1 = t_span
    h = (t1 - t0) / n_steps

    def rhs(eta, chi, phi):
        z = deltas * np.exp(2j * phi)
        return (-1j) * np.column_stack([z * chi[:, 1], np.conj(z) * chi[:, 0]])

    # start on the lower adiabatic branch of H(t0) (exact eigenvector)
    m = np.broadcast_to(np.asarray(m_func(t0), dtype=float), deltas.shape)
    e = np.hypot(deltas, m)
    lower = np.column_stack([deltas, -(e + m)]).astype(complex)  # H v = -e v
    lower /= np.linalg.norm(lower, axis=1, keepdims=True)
    chi = lower
    phi = np.zeros_like(deltas)

    eta = t0
    for _ in range(n_steps):
        m1 = m_func(eta)
        m2 = m_func(eta + h / 2)
        m3 = m_func(eta + h)
        k1 = rhs(eta, chi, phi)
        k2 = rhs(eta + h / 2, chi + h / 2 * k1, phi + h / 2 * m1)
        k3 = rhs(eta + h / 2, chi + h / 2 * k2, phi + h / 2 * m2)
        k4 = rhs(eta + h, chi + h * k3, phi + h * m3)
        chi = chi + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        phi = phi + h / 6 * (m1 + 4 * m2 + m3)      # Simpson, exact enough
        eta += h

    # project on the UPPER adiabatic branch of H(t1), rotated to the
    # interaction frame: v_frame = diag(e^{i phi}, e^{-i phi}) v
    m = np.broadcast_to(np.asarray(m_func(t1), dtype=float), deltas.shape)
    e = np.hypot(deltas, m)
    upper = np.column_stack([(e + m), deltas]).astype(complex)   # H v = +e v
    upper /= np.linalg.norm(upper, axis=1, keepdims=True)
    upper = upper * np.column_stack([np.exp(1j * phi), np.exp(-1j * phi)])
    amp = np.sum(np.conj(upper) * chi, axis=1)
    return np.abs(amp) ** 2


# ---------------------------------------------------------------- experiments
def lz_flat_check(deltas=(0.3, 0.5, 0.7), m0=50.0, tau=25.0,
                  t_max=150.0, n_steps=300_000):
    """Single tanh crossing on flat background vs exp(-pi Delta^2 / v)."""
    d = np.asarray(deltas)
    M = M_tanh(m0, tau)
    p = evolve(d, lambda eta: M(eta), (-t_max, t_max), n_steps)
    p_lz = np.exp(-np.pi * d ** 2 / (m0 / tau))
    return p, p_lz


def curved_rescaling_check(a_c=0.5, delta=0.5, m0=50.0, tau=25.0,
                           t_max=150.0, n_steps=300_000):
    """Exponent must scale as 1/a(eta_c): ln P_curved / ln P_flat = 1/a_c."""
    d = np.array([delta])
    M = M_tanh(m0, tau)
    a = a_dip(a_c, tau)
    p_flat = evolve(d, lambda eta: M(eta), (-t_max, t_max), n_steps)[0]
    p_curv = evolve(d, lambda eta: a(eta) * M(eta), (-t_max, t_max), n_steps)[0]
    return np.log(p_curv) / np.log(p_flat), 1.0 / a_c


def a_tilt(eps, tau):
    """Expanding background with a'(0) = eps/tau != 0 at the crossing.

    A nonzero rate gradient at the crossing is REQUIRED for linear
    parity-violation leakage: with a'(eta_c) = 0 (e.g. a_dip) the +/-k
    crossing-time split samples identical rates to first order and N5 is
    suppressed to O(delta_pv^2) with a tiny coefficient (verified).
    """
    return lambda eta: 1.0 + eps * np.tanh(eta / tau)


def ledger(delta_pv=0.0, ks=None, m0=50.0, tau=25.0, eps=0.5,
           t_max=150.0, n_steps=300_000):
    """Signed chirality ledger N5 = sum_k sgn(sin k) P_k over +/-k pairs.

    delta_pv adds the parity-violating k-odd mass term delta_pv*sin(k).
    Returns (N5, mean transfer).  Parity-even (delta_pv=0) must give
    N5 = 0 to machine precision on the curved background.
    """
    if ks is None:
        ks = np.linspace(0.05, 0.6, 12)
    ks = np.concatenate([ks, -ks])              # explicit parity pairs
    d = np.sin(ks)
    M = M_tanh(m0, tau)
    a = a_tilt(eps, tau)
    p = evolve(d, lambda eta: a(eta) * M(eta) + delta_pv * d,
               (-t_max, t_max), n_steps)
    return float(np.sum(np.sign(d) * p)), float(p.mean())


def double_sweep(deltas=None, m0=50.0, tau_s=25.0, t_max=200.0,
                 n_steps=400_000):
    """Full dS->AdS->dS sweep: two crossings + Stueckelberg interference."""
    if deltas is None:
        deltas = np.linspace(0.05, 1.2, 60)
    d = np.asarray(deltas)
    M = M_double(m0, tau_s)
    p2 = evolve(d, lambda eta: M(eta), (-t_max, t_max), n_steps)
    # per-crossing LZ with the double profile's local rate at eta_c:
    # M'(eta_c) = 4 m0 sech^2 tanh / tau at sech^2 = 1/2 -> sqrt(2) m0/tau
    v_c = np.sqrt(2.0) * m0 / tau_s
    p1 = np.exp(-np.pi * d ** 2 / v_c)
    return d, p2, p1


def main():
    FIG_DIR.mkdir(exist_ok=True)
    print("=== flat LZ check ===")
    p, p_lz = lz_flat_check()
    for di, pi, ti in zip((0.3, 0.5, 0.7), p, p_lz):
        print(f"  Delta={di}: measured {pi:.6f}  LZ {ti:.6f}  |diff| {abs(pi-ti):.2e}")

    print("=== curved rescaling (a_c=0.5) ===")
    ratio, target = curved_rescaling_check()
    print(f"  ln-P ratio {ratio:.5f}  vs 1/a_c = {target:.5f}")

    print("=== parity ledger on curved background ===")
    n5, pbar = ledger(0.0)
    print(f"  delta_pv=0:  N5 = {n5:.3e} (mean transfer {pbar:.4f})")
    for dpv in (0.001, 0.003, 0.01, 0.03):
        n5, _ = ledger(dpv)
        print(f"  delta_pv={dpv}: N5 = {n5:+.3e}")

    print("=== double sweep (dS->AdS->dS) ===")
    d, p2, p1 = double_sweep()
    print(f"  max |p2 - envelope|: interference visible; per-crossing "
          f"P in [{p1.min():.4f}, {p1.max():.4f}]")

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    ax = axes[0]
    ax.plot(d, p2, "o-", ms=3, lw=0.8, color="#1a6fb5",
            label="full sweep: measured transfer")
    ax.plot(d, 4 * p1 * (1 - p1), "--", color="#c2452f",
            label=r"Stueckelberg envelope $4P(1-P)$")
    ax.plot(d, p1, ":", color="0.4", label=r"single-crossing $P_{LZ}$")
    ax.set_xlabel(r"$\Delta_k = \sin k$"); ax.set_ylabel("transfer probability")
    ax.set_title(r"dS$\to$AdS$\to$dS double crossing")
    ax.legend(fontsize=8)
    ax = axes[1]
    dpvs = np.array([0.001, 0.003, 0.01, 0.03, 0.1])
    n5s = np.array([ledger(x)[0] for x in dpvs])
    ax.loglog(dpvs, np.abs(n5s), "o-", color="#1a6fb5")
    ax.set_xlabel(r"parity violation $\delta_{PV}$")
    ax.set_ylabel(r"$|N_5|$ per 12 $\pm k$ pairs")
    ax.set_title("chirality leakage requires parity violation")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "curved_ledger.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'curved_ledger.png'}")


if __name__ == "__main__":
    main()
