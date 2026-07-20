"""Phase 12: the glide referee — geometric vs photometric, SN + DESI DR2 BAO.

Phase 2a ended with: "the SN Hubble diagram alone cannot referee the
glide-vs-offset race; the verdict is hostage to the externally assumed
Omega_m."  This phase brings in the referee: DESI DR2 BAO (13
measurements, 0.295 <= z <= 2.33, official Cobaya-integrated likelihood
files, full block covariance).  BAO is PURE GEOMETRY (no photometry, no
standard-candle calibration), so the joint fit separates two readings of
any H0(z) glide:

  GEOMETRIC glide alpha_g -- the expansion history itself is deformed:
      H(z) = H0 * E_LCDM(z) * (1+z)^(-alpha_g)
  so the "H0 inferred at depth z" is H0 (1+z)^(-alpha_g) exactly; the
  reconciling value alpha_g = ln(73.4/67.4)/ln(1101) = 0.0122 carries
  SH0ES to Planck by z = 1100.  BAO sees this (DM, DH, DV all deform);
  supernovae see its distance projection.

  PHOTOMETRIC drift alpha_p -- SN standardization drifts with z
  (evolution, dust, duality violation): mu -> mu + 5 alpha_p log10(1+z).
  Invisible to BAO by construction.

Everything stays exactly linear-Gaussian at fixed (Omega_m, alpha_g):
the SN nuisances (offset, alpha_p) are GLS-profiled with the full
Pantheon+ covariance (the alpha_g = 0 member reduces EXACTLY to the
Phase 1 glide fit -- regression-gated), and the BAO normalization
s = c/(H0 r_d) enters every observable linearly and is profiled
analytically.  No MCMC anywhere.

Prior-art scope (see LOG.md): "running H0(z)" fits are an active
literature (Dainotti et al. 2021+; H0(z) diagnostics; 2025-26 claims of
evolving-H0 evidence tied to the DESI w0waCDM preference).  What this
phase adds is the explicit geometric/photometric decomposition with
exact profiling and the direct test of the RECONCILING glide in the
geometry-only channel.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cho_factor, solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cosmology import H0_REF, C_KM_S, efunc  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

ALPHA_RECONCILE = np.log(73.4 / 67.4) / np.log(1101.0)   # 0.01216
DESI_OM_LCDM = (0.2975, 0.0086)   # published DR2 BAO-alone flat-LCDM

OM_GRID = np.linspace(0.22, 0.44, 89)
AG_GRID = np.linspace(-0.10, 0.16, 131)


# ------------------------------------------------------------- BAO data
def load_bao():
    """DESI DR2 BAO means + covariance (Cobaya bao_data release files)."""
    rows = []
    for line in (DATA_DIR / "desi_dr2_bao_mean.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        z, val, q = line.split()
        rows.append((float(z), float(val), q))
    cov = np.loadtxt(DATA_DIR / "desi_dr2_bao_cov.txt")
    assert len(rows) == 13 and cov.shape == (13, 13)
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)
    z = np.array([r[0] for r in rows])
    d = np.array([r[1] for r in rows])
    kind = np.array([r[2] for r in rows])
    return z, d, kind, cov


def bao_template(z, kind, om, ag, n_nodes=200):
    """Model vector t with observable = s * t, s = c/(H0 r_d).

    DM/rd = s * I(z),  DH/rd = s / E_g(z),  DV/rd = s * (z I^2 / E_g)^{1/3}
    with E_g(z) = E_LCDM(z) (1+z)^(-ag) and I = int_0^z dz'/E_g.
    """
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    zz = 0.5 * np.outer(z, x + 1.0)
    inv_e = (1.0 + zz) ** ag / efunc(zz, om)
    I = 0.5 * z * np.sum(w * inv_e, axis=1)
    E_g = efunc(z, om) * (1.0 + z) ** (-ag)
    t = np.empty_like(z)
    t[kind == "DM_over_rs"] = I[kind == "DM_over_rs"]
    t[kind == "DH_over_rs"] = 1.0 / E_g[kind == "DH_over_rs"]
    dv = (z * I ** 2 / E_g) ** (1.0 / 3.0)
    t[kind == "DV_over_rs"] = dv[kind == "DV_over_rs"]
    return t


def bao_chi2(bao, om, ag):
    """Analytic profile over the linear scale s; returns (chi2, s_hat)."""
    z, d, kind, cov = bao
    t = bao_template(z, kind, om, ag)
    L, _ = cho_factor(cov, lower=True)
    tw = solve_triangular(L, t, lower=True)
    dw = solve_triangular(L, d, lower=True)
    s = float(tw @ dw) / float(tw @ tw)
    r = dw - s * tw
    return float(r @ r), s


# ------------------------------------------------------------- SN side
class SnProfiler:
    """GLS profile of (offset, alpha_p) at fixed (Omega_m, alpha_g),
    with the covariance Cholesky and whitened design computed once.
    At alpha_g = 0 this is EXACTLY the Phase 1 glide fit."""

    def __init__(self, df, cov, n_nodes=80):
        self.z_hd = df["zHD"].to_numpy()
        self.z_hel = df["zHEL"].to_numpy()
        self.mu_obs = df["MU_SH0ES"].to_numpy()
        self.L, _ = cho_factor(cov, lower=True)
        X = np.column_stack([-np.ones_like(self.z_hd),
                             5.0 * np.log10(1.0 + self.z_hd)])
        self.Xw = solve_triangular(self.L, X, lower=True)
        self.P = np.linalg.inv(self.Xw.T @ self.Xw)
        self.yw = solve_triangular(self.L, self.mu_obs, lower=True)
        x, w = np.polynomial.legendre.leggauss(n_nodes)
        self.zz = 0.5 * np.outer(self.z_hd, x + 1.0)   # (n_sn, n_nodes)
        self.wq = w

    def mu_grid(self, om, ags):
        """Model mu for one Omega_m and a vector of alpha_g (n_sn, n_ag)."""
        base = self.wq / efunc(self.zz, om)             # (n_sn, n_nodes)
        lz = np.log1p(self.zz)
        # I(ag) = 0.5 z sum_j base_j exp(ag * ln(1+z_j))
        I = 0.5 * self.z_hd[:, None] * np.einsum(
            "sj,sja->sa", base, np.exp(lz[:, :, None] * ags[None, None, :]))
        dl = (1.0 + self.z_hel)[:, None] * (C_KM_S / H0_REF) * I
        return 5.0 * np.log10(dl) + 25.0

    def profile(self, om, ags):
        """For each alpha_g in ags (model mu computed once): the
        (offset, alpha_p)-profiled chi2, alpha_p_hat, and the
        offset-only-profiled chi2 (the alpha_p == 0 variant)."""
        mu = self.mu_grid(om, np.asarray(ags))
        mw = solve_triangular(self.L, mu, lower=True)
        rw = self.yw[:, None] - mw
        beta = self.P @ (self.Xw.T @ rw)                # (2, n_ag)
        resid = rw - self.Xw @ beta
        chi2 = np.sum(resid ** 2, axis=0)
        xw0 = self.Xw[:, :1]
        p0 = 1.0 / (xw0.T @ xw0).item()
        beta0 = p0 * (xw0.T @ rw)
        resid0 = rw - xw0 @ beta0
        chi2_0 = np.sum(resid0 ** 2, axis=0)
        return chi2, beta[1], chi2_0


# ------------------------------------------------------------ the scan
def scan(bao, snp, om_grid=OM_GRID, ag_grid=AG_GRID):
    chi2_bao = np.empty((len(om_grid), len(ag_grid)))
    chi2_sn = np.empty_like(chi2_bao)
    chi2_sn0 = np.empty_like(chi2_bao)
    alpha_p = np.empty_like(chi2_bao)
    for i, om in enumerate(om_grid):
        for j, ag in enumerate(ag_grid):
            chi2_bao[i, j], _ = bao_chi2(bao, om, ag)
        chi2_sn[i], alpha_p[i], chi2_sn0[i] = snp.profile(om, ag_grid)
    return {"om": om_grid, "ag": ag_grid, "bao": chi2_bao, "sn": chi2_sn,
            "sn_geo_only": chi2_sn0, "alpha_p": alpha_p}


def profile_1d(chi2, axis):
    """Profile chi2 over the other axis; return delta-chi2 curve."""
    prof = chi2.min(axis=axis)
    return prof - prof.min()


def interval_from_profile(x, dchi2, level=1.0):
    """Best fit and Delta-chi2 = level crossing points (linear interp)."""
    i = int(np.argmin(dchi2))
    lo, hi = np.nan, np.nan
    for k in range(i, 0, -1):
        if dchi2[k - 1] >= level > dchi2[k]:
            lo = np.interp(level, [dchi2[k], dchi2[k - 1]], [x[k], x[k - 1]])
            break
    for k in range(i, len(x) - 1):
        if dchi2[k + 1] >= level > dchi2[k]:
            hi = np.interp(level, [dchi2[k], dchi2[k + 1]], [x[k], x[k + 1]])
            break
    return x[i], lo, hi


def main():
    from data_io import load_cut_sample
    FIG_DIR.mkdir(exist_ok=True)
    bao = load_bao()
    df, cov = load_cut_sample()
    snp = SnProfiler(df, cov)

    print("=== control: DESI DR2 BAO alone, flat LCDM (alpha_g = 0) ===")
    oms = np.linspace(0.24, 0.36, 241)
    c = np.array([bao_chi2(bao, om, 0.0)[0] for om in oms])
    om_hat, om_lo, om_hi = interval_from_profile(oms, c - c.min())
    print(f"  Omega_m = {om_hat:.4f} [{om_lo:.4f}, {om_hi:.4f}]  "
          f"(published: {DESI_OM_LCDM[0]} +/- {DESI_OM_LCDM[1]}); "
          f"chi2_min = {c.min():.2f} / {13 - 2} dof")

    print("=== joint scan: (Omega_m, alpha_g) with SN nuisances profiled ===")
    res = scan(bao, snp)
    joint = res["bao"] + res["sn"]
    ij = np.unravel_index(np.argmin(joint), joint.shape)
    om_b, ag_b = res["om"][ij[0]], res["ag"][ij[1]]
    ap_b = res["alpha_p"][ij]
    d_ag = profile_1d(joint, 0)
    ag_hat, ag_lo, ag_hi = interval_from_profile(res["ag"], d_ag)
    d_om = profile_1d(joint, 1)
    om_hat2, om_lo2, om_hi2 = interval_from_profile(res["om"], d_om)
    print(f"  joint best: Omega_m = {om_b:.4f}, alpha_g = {ag_b:+.4f}, "
          f"alpha_p(at best) = {ap_b:+.4f}")
    print(f"  alpha_g = {ag_hat:+.4f} [{ag_lo:+.4f}, {ag_hi:+.4f}]  "
          f"(geometric channel, BAO-refereed)")
    print(f"  Omega_m = {om_hat2:.4f} [{om_lo2:.4f}, {om_hi2:.4f}]")
    # BAO-only alpha_g (Omega_m profiled) for attribution
    d_ag_bao = profile_1d(res["bao"], 0)
    agb, agb_lo, agb_hi = interval_from_profile(res["ag"], d_ag_bao)
    print(f"  BAO-only alpha_g = {agb:+.4f} [{agb_lo:+.4f}, {agb_hi:+.4f}]")

    print("=== the reconciling geometric glide, tested ===")
    j_rec = int(np.argmin(np.abs(res["ag"] - ALPHA_RECONCILE)))
    dchi2_rec = d_ag[j_rec]
    print(f"  alpha_g = {ALPHA_RECONCILE:.4f} (73.4 -> 67.4 by z=1100): "
          f"Delta chi2 = {dchi2_rec:.1f} vs joint best "
          f"(~{np.sqrt(max(dchi2_rec, 0)):.1f} sigma, 1 dof)")
    # all-geometric interpretation (alpha_p = 0): SN must carry the glide
    joint0 = res["bao"] + res["sn_geo_only"]
    d_ag0 = profile_1d(joint0, 0)
    ag0, ag0_lo, ag0_hi = interval_from_profile(res["ag"], d_ag0)
    print(f"  all-geometric variant (alpha_p == 0): alpha_g = {ag0:+.4f} "
          f"[{ag0_lo:+.4f}, {ag0_hi:+.4f}]; Delta chi2(reconciling) = "
          f"{d_ag0[j_rec]:.1f}")

    print("=== photometric channel along the joint ridge ===")
    i_best = ij[0]
    ap_row = res["alpha_p"][i_best]
    sig_ap = np.sqrt(snp.P[1, 1])
    print(f"  at joint Omega_m: alpha_p = {ap_row[j_rec]:+.4f} +/- "
          f"{sig_ap:.4f} if the reconciling glide were geometric; "
          f"alpha_p = {ap_b:+.4f} +/- {sig_ap:.4f} at the joint best fit")

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
    ax = axes[0]
    levels = [2.30, 6.18]     # 68/95% for 2 dof
    for c2, color, label in ((res["bao"], "#1a6fb5", "DESI DR2 BAO"),
                             (res["sn"], "#c2452f", "Pantheon+ (profiled)"),
                             (joint, "k", "joint")):
        d2 = c2 - c2.min()
        ax.contour(res["ag"], res["om"], d2, levels=levels,
                   colors=color, linewidths=(1.6, 0.9))
        ax.plot([], [], color=color, label=label)
    ax.axvline(ALPHA_RECONCILE, color="#7b3fa0", ls="--", lw=1.2,
               label=r"reconciling $\alpha_g = 0.0122$")
    ax.axvline(0, color="0.6", lw=0.8)
    ax.set_xlabel(r"$\alpha_g$ (geometric glide)")
    ax.set_ylabel(r"$\Omega_m$")
    ax.set_title("the referee arrives: geometry vs photometry")
    ax.legend(fontsize=7, loc="upper left")
    ax = axes[1]
    ax.plot(res["ag"], d_ag, "k-", lw=1.6, label="joint")
    ax.plot(res["ag"], d_ag_bao, color="#1a6fb5", lw=1.2, label="BAO only")
    ax.plot(res["ag"], d_ag0, color="#2e7d32", lw=1.2,
            label=r"all-geometric ($\alpha_p\equiv 0$)")
    ax.axvline(ALPHA_RECONCILE, color="#7b3fa0", ls="--", lw=1.2)
    ax.axhline(1, color="0.7", lw=0.7)
    ax.axhline(4, color="0.7", lw=0.7)
    ax.set_ylim(0, 30)
    ax.set_xlabel(r"$\alpha_g$")
    ax.set_ylabel(r"$\Delta\chi^2$ (profiled)")
    ax.set_title("the geometric glide, measured")
    ax.legend(fontsize=8)
    ax = axes[2]
    z, d, kind, bcov = bao
    t0 = bao_template(z, kind, om_hat2, 0.0)
    _, s0 = bao_chi2(bao, om_hat2, 0.0)
    err = np.sqrt(np.diag(bcov))
    for kd, marker, color in (("DM_over_rs", "o", "#1a6fb5"),
                              ("DH_over_rs", "s", "#c2452f"),
                              ("DV_over_rs", "D", "#2e7d32")):
        m = kind == kd
        ax.errorbar(z[m], (d[m] / (s0 * t0[m]) - 1) * 100,
                    yerr=err[m] / (s0 * t0[m]) * 100, fmt=marker, ms=5,
                    capsize=3, color=color, label=kd.split("_")[0])
    zg = np.geomspace(0.25, 2.5, 100)
    for ag, ls in ((ALPHA_RECONCILE, "--"), (-ALPHA_RECONCILE, ":")):
        # leading-order fractional deformation of DM and DH
        ax.plot(zg, (np.power(1 + zg, ag) - 1) * 100, ls, color="#7b3fa0",
                lw=1.2,
                label=rf"$\alpha_g = {ag:+.4f}$ ($D_H$ tilt)" if ag > 0 else None)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"$z$")
    ax.set_ylabel(r"BAO residual vs best flat $\Lambda$CDM  [%]")
    ax.set_title("DESI DR2 residuals vs the reconciling tilt")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "glide_referee.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'glide_referee.png'}")

    # csv of the joint profile
    lines = ["alpha_g,dchi2_joint,dchi2_bao_only,dchi2_all_geometric"]
    for j, ag in enumerate(res["ag"]):
        lines.append(f"{ag:+.5f},{d_ag[j]:.3f},{d_ag_bao[j]:.3f},"
                     f"{d_ag0[j]:.3f}")
    (FIG_DIR / "glide_referee.csv").write_text("\n".join(lines))
    print(f"wrote {FIG_DIR / 'glide_referee.csv'}")


if __name__ == "__main__":
    main()
