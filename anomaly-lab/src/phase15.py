"""Phase 15: the w0-wa ladder — does drift freedom still silence the SNe?

Phase 14's sharpest finding was proved only in the one-parameter glide
compression, where the deformation's mu-projection is EXACTLY the tilt
that the photometric-drift nuisance absorbs.  A two-parameter CPL dark
energy, w(a) = w0 + wa(1-a), has genuine shape freedom beyond a tilt —
if supernovae retain discriminating power anywhere, it is here.  This
phase rebuilds the full anchored ladder of Phase 13 on the CPL
background

    E^2(z) = Om (1+z)^3 + (1-Om) (1+z)^{3(1+w0+wa)} e^{-3 wa z/(1+z)}

(dark energy integrated exactly below z_t = 10, negligible and dropped
above; high leg matter+radiation, closure-calibrated at the Planck
reference exactly as Phase 13), and measures:

  (1) the SN chi2 span over the (w0, wa) plane with the drift nuisance
      profiled vs frozen — the generalization of Phase 14's Finding 1;
  (2) the ladder's preference for CPL over LCDM with and without drift
      freedom and with and without SH0ES;
  (3) a validation point: with drift frozen and no SH0ES the fit should
      land near the published DESI DR2 + CMB + Pantheon+ w0waCDM values
      (w0 ~ -0.84, wa ~ -0.6).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cosmology import C_KM_S  # noqa: E402
from phase12 import SnProfiler, load_bao  # noqa: E402
from phase13 import (  # noqa: E402
    BBN_OB, CMB_ICOV, CMB_MEAN, OMEGA_R, REF, SH0ES, r_drag, sound_horizon,
    z_star_hs)

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

Z_T = 10.0                       # DE integrated exactly below this

W0_GRID = np.linspace(-1.35, -0.45, 31)
WA_GRID = np.linspace(-1.6, 0.6, 23)
OM_GRID = np.linspace(0.27, 0.35, 17)
DESI_PUB = (-0.838, -0.62)       # DR2+CMB+Pantheon+ (LOG Phase 3 provenance)


def fde(z, w0, wa):
    """rho_DE(z)/rho_DE(0) for CPL."""
    return (1.0 + z) ** (3 * (1 + w0 + wa)) * np.exp(-3 * wa * z / (1 + z))


def e_cpl(z, om, w0, wa):
    return np.sqrt(om * (1 + z) ** 3 + (1 - om) * fde(z, w0, wa))


# ------------------------------------------------------------- SN side
def sn_profile_cpl(snp, om, w0, wa_grid):
    """(chi2 drift-free, alpha_p, chi2 drift-frozen) over wa_grid,
    reusing the SnProfiler's precomputed whitened machinery."""
    wa_grid = np.asarray(wa_grid)
    e = np.stack([e_cpl(snp.zz, om, w0, wa) for wa in wa_grid], axis=2)
    I = 0.5 * snp.z_hd[:, None] * np.einsum("j,sja->sa", snp.wq, 1.0 / e)
    dl = (1.0 + snp.z_hel)[:, None] * (C_KM_S / 70.0) * I
    mu = 5.0 * np.log10(dl) + 25.0
    mw = solve_triangular(snp.L, mu, lower=True)
    rw = snp.yw[:, None] - mw
    beta = snp.P @ (snp.Xw.T @ rw)
    resid = rw - snp.Xw @ beta
    chi2 = np.sum(resid ** 2, axis=0)
    xw0 = snp.Xw[:, :1]
    p0 = 1.0 / (xw0.T @ xw0).item()
    beta0 = p0 * (xw0.T @ rw)
    resid0 = rw - xw0 @ beta0
    return chi2, beta[1], np.sum(resid0 ** 2, axis=0)


# ------------------------------------------------------------ BAO side
def bao_template_cpl(z, kind, om, w0, wa, n_nodes=200):
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    zz = 0.5 * np.outer(z, x + 1.0)
    I = 0.5 * z * np.sum(w / e_cpl(zz, om, w0, wa), axis=1)
    E = e_cpl(z, om, w0, wa)
    t = np.empty_like(z)
    t[kind == "DM_over_rs"] = I[kind == "DM_over_rs"]
    t[kind == "DH_over_rs"] = 1.0 / E[kind == "DH_over_rs"]
    dv = (z * I ** 2 / E) ** (1.0 / 3.0)
    t[kind == "DV_over_rs"] = dv[kind == "DV_over_rs"]
    return t


# ------------------------------------------------------- CMB legs (z_t=10)
def leg_low_cpl(om, w0, wa, n=800):
    z = np.linspace(0.0, Z_T, n)
    return float(np.trapezoid(1.0 / e_cpl(z, om, w0, wa), z))


def f10_exact(omh2, z_hi, n=2500):
    lz = np.linspace(np.log(1 + Z_T), np.log(1 + z_hi), n)
    z = np.exp(lz) - 1
    e = np.sqrt(omh2 * (1 + z) ** 3 + OMEGA_R * (1 + z) ** 4)
    return float(np.trapezoid((1 + z) / e, lz))


def _cal15():
    """Closure: this pipeline's D_M at the Planck reference must give
    l_A = 301.4707 exactly (cf. Phase 13; new leg split => new factor)."""
    h, ob = REF["h"], REF["ob"]
    om = REF["om_h2"] / h ** 2
    zs = z_star_hs(ob, REF["om_h2"])
    d_ref = (C_KM_S / 100.0) * (leg_low_cpl(om, -1.0, 0.0) / h
                                + f10_exact(REF["om_h2"], zs))
    rs_raw = sound_horizon(zs, ob, REF["om_h2"])
    return np.pi * d_ref / (CMB_MEAN[1] * rs_raw)


CAL15_STAR = _cal15()


class CplLadder:
    """Phase 13's AnchorFit rebuilt for CPL with the z_t = 10 split."""

    def __init__(self, bao, snp):
        self.bao = bao
        self.snp = snp
        self.h_grid = np.linspace(0.62, 0.78, 321)     # step 5e-4
        self.ob_grid = np.linspace(0.02150, 0.02320, 69)
        self.omh2_grid = np.linspace(0.085, 0.245, 121)
        no, nb = len(self.omh2_grid), len(self.ob_grid)
        self.rd_tab = np.empty((no, nb))
        self.rs_tab = np.empty((no, nb))
        self.F_tab = np.empty((no, nb))
        for a, omh2 in enumerate(self.omh2_grid):
            for b, ob in enumerate(self.ob_grid):
                self.rd_tab[a, b] = r_drag(ob, omh2)
                zs = z_star_hs(ob, omh2)
                self.rs_tab[a, b] = CAL15_STAR * sound_horizon(zs, ob, omh2)
                self.F_tab[a, b] = f10_exact(omh2, zs)

    def _interp(self, omh2_vec):
        out = []
        for tab in (self.rd_tab, self.rs_tab, self.F_tab):
            cols = [np.interp(omh2_vec, self.omh2_grid, tab[:, b])
                    for b in range(tab.shape[1])]
            out.append(np.stack(cols, axis=1))
        return out

    def chi2_cube(self, use_cmb=True, use_shoes=True, use_bbn=True,
                  sn_variant="free", om_grid=OM_GRID, w0_grid=W0_GRID,
                  wa_grid=WA_GRID):
        z_b, d_b, kind_b, cov_b = self.bao
        icov_b = np.linalg.inv(cov_b)
        dd = float(d_b @ icov_b @ d_b)
        hh = self.h_grid[:, None]
        oo = self.ob_grid[None, :]
        prior = np.zeros((len(self.h_grid), len(self.ob_grid)))
        if use_bbn:
            prior = prior + ((oo - BBN_OB[0]) / BBN_OB[1]) ** 2
        if use_shoes:
            prior = prior + ((100 * hh - SH0ES[0]) / SH0ES[1]) ** 2
        cube = np.full((len(om_grid), len(w0_grid), len(wa_grid)), np.inf)
        h_at = np.zeros_like(cube)
        for i, om in enumerate(om_grid):
            omh2_vec = om * self.h_grid ** 2
            rd, rs, F = self._interp(omh2_vec)
            scale = C_KM_S / (100.0 * hh * rd)
            for j, w0 in enumerate(w0_grid):
                c_sn, ap, c_sn0 = sn_profile_cpl(self.snp, om, w0, wa_grid)
                sn_term = c_sn if sn_variant == "free" else c_sn0
                for k, wa in enumerate(wa_grid):
                    t = bao_template_cpl(z_b, kind_b, om, w0, wa)
                    tt = float(t @ icov_b @ t)
                    td = float(t @ icov_b @ d_b)
                    c_tot = tt * scale ** 2 - 2 * td * scale + dd \
                        + sn_term[k] + prior
                    if use_cmb:
                        low = leg_low_cpl(om, w0, wa)
                        dm = (C_KM_S / 100.0) * (low / hh + F)
                        v0 = 100 * np.sqrt(om) * hh / C_KM_S * dm \
                            - CMB_MEAN[0]
                        v1 = np.pi * dm / rs - CMB_MEAN[1]
                        v2 = (oo - CMB_MEAN[2]) * np.ones_like(hh)
                        c_tot = c_tot + (
                            CMB_ICOV[0, 0] * v0 ** 2
                            + CMB_ICOV[1, 1] * v1 ** 2
                            + CMB_ICOV[2, 2] * v2 ** 2
                            + 2 * CMB_ICOV[0, 1] * v0 * v1
                            + 2 * CMB_ICOV[0, 2] * v0 * v2
                            + 2 * CMB_ICOV[1, 2] * v1 * v2)
                    idx = np.unravel_index(np.argmin(c_tot), c_tot.shape)
                    cube[i, j, k] = c_tot[idx]
                    h_at[i, j, k] = self.h_grid[idx[0]]
        return cube, h_at


def summarize(cube, h_at, w0_grid=W0_GRID, wa_grid=WA_GRID,
              om_grid=OM_GRID):
    ijk = np.unravel_index(np.argmin(cube), cube.shape)
    j_l = int(np.argmin(np.abs(w0_grid + 1.0)))
    k_l = int(np.argmin(np.abs(wa_grid)))
    d_lcdm = cube[:, j_l, k_l].min() - cube.min()
    return {"om": om_grid[ijk[0]], "w0": w0_grid[ijk[1]],
            "wa": wa_grid[ijk[2]], "h": h_at[ijk],
            "chi2": cube.min(), "d_lcdm": d_lcdm}


def main():
    from data_io import load_cut_sample
    FIG_DIR.mkdir(exist_ok=True)
    bao = load_bao()
    df, cov = load_cut_sample()
    snp = SnProfiler(df, cov)
    lad = CplLadder(bao, snp)
    print(f"closure factor CAL15 = {CAL15_STAR:.4f}")

    print("=== (1) SN informativeness on the (w0, wa) plane ===")
    spans = {}
    for label, col in (("drift-free", 0), ("drift-frozen", 2)):
        vals = []
        for om in (0.29, 0.31, 0.33):
            for w0 in W0_GRID[::3]:
                out = sn_profile_cpl(snp, om, w0, WA_GRID)
                vals.append(out[col])
        v = np.array(vals)
        spans[label] = float(v.max() - v.min())
        print(f"  SN chi2 span over (Om x w0 x wa) [{label}]: "
              f"{spans[label]:.2f}")
    print(f"  ratio frozen/free = {spans['drift-frozen']/spans['drift-free']:.1f}x")

    print("=== (2) the CPL ladder, four ways ===")
    results = {}
    for name, kw in (
            ("full, drift-free", {}),
            ("full, drift-frozen", {"sn_variant": "frozen"}),
            ("no SH0ES, drift-free", {"use_shoes": False}),
            ("no SH0ES, drift-frozen", {"use_shoes": False,
                                        "sn_variant": "frozen"})):
        cube, h_at = lad.chi2_cube(**kw)
        s = summarize(cube, h_at)
        results[name] = (cube, s)
        print(f"  {name:24s}: (w0, wa) = ({s['w0']:+.2f}, {s['wa']:+.2f}), "
              f"Om = {s['om']:.3f}, H0 = {100*s['h']:.1f}, "
              f"dchi2(LCDM) = {s['d_lcdm']:.2f}")

    s_val = results["no SH0ES, drift-frozen"][1]
    print(f"=== (3) validation vs published DESI DR2+CMB+Pantheon+ "
          f"({DESI_PUB[0]:+.2f}, {DESI_PUB[1]:+.2f}): "
          f"this pipeline ({s_val['w0']:+.2f}, {s_val['wa']:+.2f}) ===")

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6))
    for ax, name, color in (
            (axes[0], "no SH0ES, drift-frozen", "#c2452f"),
            (axes[1], "no SH0ES, drift-free", "#1a6fb5")):
        cube = results[name][0]
        d2 = cube.min(axis=0) - cube.min()
        ax.contour(WA_GRID, W0_GRID, d2, levels=[2.30, 6.18],
                   colors=color, linewidths=(1.6, 0.9))
        ax.plot(*(results[name][1]["wa"], results[name][1]["w0"]), "o",
                color=color, ms=5)
        ax.plot(DESI_PUB[1], DESI_PUB[0], "k*", ms=11,
                label="published DESI DR2+CMB+Pantheon+")
        ax.plot(0.0, -1.0, "ks", ms=7, label=r"$\Lambda$CDM")
        ax.set_xlabel(r"$w_a$")
        ax.set_ylabel(r"$w_0$")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "cpl_ladder.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'cpl_ladder.png'}")

    lines = ["variant,om,w0,wa,H0,dchi2_lcdm"]
    for name, (cube, s) in results.items():
        lines.append(f"{name},{s['om']:.4f},{s['w0']:+.3f},{s['wa']:+.3f},"
                     f"{100*s['h']:.2f},{s['d_lcdm']:.3f}")
    (FIG_DIR / "cpl_ladder.csv").write_text("\n".join(lines))
    print(f"wrote {FIG_DIR / 'cpl_ladder.csv'}")


if __name__ == "__main__":
    main()
