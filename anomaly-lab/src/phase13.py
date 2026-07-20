"""Phase 13: the anchors weigh in — can ANY late-time glide carry the tension?

Phase 12's verdict: late-time SHAPE alone constrains the geometric glide
only to alpha_g = +0.036 +/- 0.06.  The anchors, however, make absolute
statements: SH0ES calibrates H(z~0) = 73.04 +/- 1.04; BAO+BBN calibrates
the z ~ 0.3-2.3 rulers (r_d from standard pre-recombination physics with
omega_b from BBN); the CMB acoustic scale calibrates the distance to
z_* = 1090 at 0.03%.  Naively the first two alone can be reconciled by a
glide: 73.04/68.5 requires alpha_g ~ 0.10 by z ~ 1, and the shape data
permit it at ~1 sigma.  This phase asks the complete question with all
three anchors and both shapes simultaneously:

    H(z) = 100 h E_LCDM(z) (1+z)^(-alpha_g)   for z <= z_t = 3
    H(z) = 100 h E_LCDM(z)                    for z  > z_t

(a LATE-TIME deformation: the early universe is standard, r_d and r_*
are unmodified, and the CMB feels the glide only through the z < 3 leg
of D_M(z_*)).  Data: DESI DR2 BAO (absolute, r_d from the Aubourg-type
formula cross-checked against direct integration), Pantheon+ shape
(offset and photometric drift alpha_p profiled, full covariance), BBN
omega_b (Schoeneberg 2024: 0.02218 +/- 0.00055), Planck 2018 distance
priors (R, l_A, omega_b; Chen-Huang-Wang 2019, LCDM column), and the
SH0ES anchor 73.04 +/- 1.04.

Sound horizons are computed by direct integration of c_s/H through the
radiation era with Hu-Sugiyama z_* and Eisenstein-Hu z_d, then
SELF-CALIBRATED at the Planck reference point (multiplicative constants
fixing r_* and r_d to the Planck 2018 values 144.43 / 147.09 Mpc at the
reference parameters); the LCDM control fit must then land on the
published Planck/DESI values -- that gate, not the fitting formulas, is
what the conclusions ride on.  Distance priors are valid for smooth
late-time modifications (checked for wCDM/CPL by CHW); the glide
qualifies.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cosmology import C_KM_S  # noqa: E402
from phase12 import SnProfiler, bao_template, load_bao  # noqa: E402

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"

# ------------------------------------------------------------- constants
OMEGA_G = 2.4728e-5          # photon density omega_gamma h^2 (T0 = 2.7255K)
N_EFF = 3.044
OMEGA_R = OMEGA_G * (1.0 + 0.2271 * N_EFF)
Z_T = 3.0                    # glide switched off above this (late-time)

BBN_OB = (0.02218, 0.00055)          # Schoeneberg 2024, used by DESI
SH0ES = (73.04, 1.04)                # Riess et al. 2022 baseline
# Planck 2018 distance priors (Chen, Huang & Wang 2019, LCDM):
CMB_MEAN = np.array([1.750235, 301.4707, 0.02235976])       # R, l_A, omega_b
CMB_SIG = np.array([0.00464, 0.090, 0.00015])
CMB_CORR = np.array([[1.00, 0.46, -0.66],
                     [0.46, 1.00, -0.33],
                     [-0.66, -0.33, 1.00]])
CMB_ICOV = np.linalg.inv(CMB_CORR * np.outer(CMB_SIG, CMB_SIG))
# Planck 2018 reference point for sound-horizon self-calibration
REF = {"ob": 0.02237, "om_h2": 0.1430, "h": 0.6736,
       "r_star": 144.43, "r_drag": 147.09}


# --------------------------------------------- early universe machinery
def z_star_hs(ob, om):
    """Hu & Sugiyama fitting formula for photon decoupling z_*."""
    g1 = 0.0783 * ob ** -0.238 / (1 + 39.5 * ob ** 0.763)
    g2 = 0.560 / (1 + 21.1 * ob ** 1.81)
    return 1048.0 * (1 + 0.00124 * ob ** -0.738) * (1 + g1 * om ** g2)


def z_drag_eh(ob, om):
    """Eisenstein & Hu fitting formula for the drag epoch z_d."""
    b1 = 0.313 * om ** -0.419 * (1 + 0.607 * om ** 0.674)
    b2 = 0.238 * om ** 0.223
    return (1291.0 * om ** 0.251 / (1 + 0.659 * om ** 0.828)
            * (1 + b1 * ob ** b2))


def sound_horizon(z_end, ob, om, n=4000):
    """r_s(z_end) = int_{z_end}^inf c_s dz / H, direct integration.

    H in km/s/Mpc uses only om = Omega_m h^2 and radiation (dark energy
    negligible above z ~ 100); log-spaced grid to z = 1e8.
    """
    lz = np.linspace(np.log(1 + z_end), np.log(1e8), n)
    z = np.exp(lz) - 1
    h_z = 100.0 * np.sqrt(om * (1 + z) ** 3 + OMEGA_R * (1 + z) ** 4)
    r_b = 0.75 * (ob / OMEGA_G) / (1 + z)
    c_s = C_KM_S / np.sqrt(3 * (1 + r_b))
    integrand = c_s / h_z * (1 + z)          # dz = (1+z) dlz
    return float(np.trapezoid(integrand, lz))


def _calibrations():
    """r_d: calibrated to the Planck value 147.09 Mpc at the reference
    point (its absolute scale is then TESTED by the DESI+BBN H0 control
    gate).  r_*: calibrated by CLOSURE — chosen so that this pipeline's
    own D_M(z_*) at the Planck reference reproduces l_A = 301.4707
    exactly, making the distance-prior likelihood peak at the Planck
    LCDM point by construction (pipeline-convention independence); the
    R prior is left untouched and lands within 0.1 sigma at reference."""
    zs = z_star_hs(REF["ob"], REF["om_h2"])
    rs_raw = sound_horizon(zs, REF["ob"], REF["om_h2"])
    rd_raw = sound_horizon(z_drag_eh(REF["ob"], REF["om_h2"]),
                           REF["ob"], REF["om_h2"])
    h = REF["h"]
    om = REF["om_h2"] / h ** 2
    d_ref = (C_KM_S / 100.0) * (leg_low(om, 0.0) / h
                                + leg_high(om, h, REF["ob"], zs))
    cal_star = np.pi * d_ref / (CMB_MEAN[1] * rs_raw)
    return cal_star, REF["r_drag"] / rd_raw


def r_star(ob, om):
    return CAL_STAR * sound_horizon(z_star_hs(ob, om), ob, om)


def r_drag(ob, om):
    return CAL_DRAG * sound_horizon(z_drag_eh(ob, om), ob, om)


# --------------------------------------------- late-time distance legs
def leg_low(omega_m, ag, n=600):
    """int_0^{z_t} dz/E_mod with E_mod = E_LCDM (1+z)^(-ag), and the BAO
    comoving integrals are inherited from phase12's bao_template."""
    z = np.linspace(0.0, Z_T, n)
    e = np.sqrt(omega_m * (1 + z) ** 3 + (1 - omega_m)) \
        * (1 + z) ** (-ag)
    return float(np.trapezoid(1.0 / e, z))


def leg_high(omega_m, h, ob, z_hi, n=3000):
    """int_{z_t}^{z_hi} dz/(H/100) with radiation (h-free units)."""
    om_h2 = omega_m * h ** 2
    ol_h2 = h ** 2 - om_h2 - OMEGA_R
    lz = np.linspace(np.log(1 + Z_T), np.log(1 + z_hi), n)
    z = np.exp(lz) - 1
    e = np.sqrt(om_h2 * (1 + z) ** 3 + OMEGA_R * (1 + z) ** 4
                + ol_h2)
    return float(np.trapezoid((1 + z) / e, lz))


CAL_STAR, CAL_DRAG = _calibrations()


# ------------------------------------------------------------- the fit
class AnchorFit:
    """chi2 pieces on a (Omega_m, alpha_g) grid with (h, omega_b)
    profiled on inner grids.  The expensive early-universe quantities
    (r_*, r_d, the z_t -> z_* matter+radiation distance leg F, and the
    dark-energy correction G) are tabulated ONCE on an (om_h2, ob) grid
    and bilinearly interpolated; everything else is vectorized algebra.

    D_high(om_h2, ol_h2, ob) = F(om_h2, ob) + ol_h2 * G(om_h2), where
    F = int_{z_t}^{z_*} dz/H_mr (H_mr: matter+radiation, in units of
    100 km/s/Mpc) and G = -(1/2) int dz H_mr^{-3} is the first-order
    dark-energy correction (relative error < 1e-4 of the leg, checked
    in the gates against exact integration)."""

    def __init__(self, bao, snp, h_grid=None, ob_grid=None):
        self.bao = bao
        self.snp = snp
        # inner-grid steps matter: h step 5e-4 (0.05 km/s) keeps the
        # profiled chi2 smooth (0.002 scallops the alpha_g profile and
        # fakes narrow intervals -- caught during development)
        self.h_grid = (np.linspace(0.64, 0.76, 241) if h_grid is None
                       else h_grid)
        self.ob_grid = (np.linspace(0.02150, 0.02320, 69) if ob_grid is None
                        else ob_grid)
        self.omh2_grid = np.linspace(0.085, 0.245, 121)
        nb, no = len(self.ob_grid), len(self.omh2_grid)
        self.rd_tab = np.empty((no, nb))
        self.rs_tab = np.empty((no, nb))
        self.F_tab = np.empty((no, nb))
        self.G_tab = np.empty(no)
        for a, omh2 in enumerate(self.omh2_grid):
            self.G_tab[a] = self._g_exact(omh2)
            for b, ob in enumerate(self.ob_grid):
                self.rd_tab[a, b] = r_drag(ob, omh2)
                self.rs_tab[a, b] = r_star(ob, omh2)
                self.F_tab[a, b] = self._f_exact(omh2, z_star_hs(ob, omh2))

    @staticmethod
    def _f_exact(omh2, z_hi, n=2500):
        lz = np.linspace(np.log(1 + Z_T), np.log(1 + z_hi), n)
        z = np.exp(lz) - 1
        e = np.sqrt(omh2 * (1 + z) ** 3 + OMEGA_R * (1 + z) ** 4)
        return float(np.trapezoid((1 + z) / e, lz))

    @staticmethod
    def _g_exact(omh2, n=2000):
        z = np.linspace(Z_T, 50.0, n)
        e = np.sqrt(omh2 * (1 + z) ** 3 + OMEGA_R * (1 + z) ** 4)
        return float(-0.5 * np.trapezoid(e ** -3, z))

    def _interp_tables(self, omh2_vec):
        """Interpolate the (om_h2, ob) tables along om_h2 -> (nh, nob)."""
        out = []
        for tab in (self.rd_tab, self.rs_tab, self.F_tab):
            cols = [np.interp(omh2_vec, self.omh2_grid, tab[:, b])
                    for b in range(tab.shape[1])]
            out.append(np.stack(cols, axis=1))
        g = np.interp(omh2_vec, self.omh2_grid, self.G_tab)
        return out[0], out[1], out[2], g

    def chi2_grid(self, om_grid, ag_grid, use_cmb=True, use_shoes=True,
                  use_bbn=True, sn_variant="free"):
        """Returns chi2(om, ag) with (h, ob) profiled, the profiling
        h at the optimum, and the SN alpha_p at each grid point."""
        z_b, d_b, kind_b, cov_b = self.bao
        icov_b = np.linalg.inv(cov_b)
        n_om, n_ag = len(om_grid), len(ag_grid)
        chi2 = np.full((n_om, n_ag), np.inf)
        h_best = np.zeros((n_om, n_ag))
        alpha_p = np.zeros((n_om, n_ag))
        hh = self.h_grid[:, None]                      # (nh, 1)
        oo = self.ob_grid[None, :]                     # (1, nob)
        dd = float(d_b @ icov_b @ d_b)
        prior = np.zeros((len(self.h_grid), len(self.ob_grid)))
        if use_bbn:
            prior = prior + ((oo - BBN_OB[0]) / BBN_OB[1]) ** 2
        if use_shoes:
            prior = prior + ((100 * hh - SH0ES[0]) / SH0ES[1]) ** 2
        for i, om in enumerate(om_grid):
            c_sn, ap, c_sn0 = self.snp.profile(om, ag_grid)
            sn_term = c_sn if sn_variant == "free" else c_sn0
            alpha_p[i] = ap
            omh2_vec = om * self.h_grid ** 2
            rd, rs, F, g = self._interp_tables(omh2_vec)
            olh2 = (self.h_grid ** 2 - omh2_vec - OMEGA_R)[:, None]
            d_high = F + olh2 * g[:, None]             # (nh, nob), units c/100
            scale = C_KM_S / (100.0 * hh * rd)         # (nh, nob)
            for j, ag in enumerate(ag_grid):
                t = bao_template(z_b, kind_b, om, ag)
                tt = float(t @ icov_b @ t)
                td = float(t @ icov_b @ d_b)
                c_tot = tt * scale ** 2 - 2 * td * scale + dd \
                    + sn_term[j] + prior
                if use_cmb:
                    low = leg_low(om, ag)
                    # low leg is in E = H/(100h) units; the tabulated
                    # high leg (F, G) is in H/100 units (h-free)
                    dm = (C_KM_S / 100.0) * (low / hh + d_high)
                    r_shift = 100.0 * np.sqrt(om) * hh / C_KM_S * dm
                    l_a = np.pi * dm / rs
                    v0 = r_shift - CMB_MEAN[0]
                    v1 = l_a - CMB_MEAN[1]
                    v2 = (oo - CMB_MEAN[2]) * np.ones_like(hh)
                    c_tot = c_tot + (
                        CMB_ICOV[0, 0] * v0 ** 2 + CMB_ICOV[1, 1] * v1 ** 2
                        + CMB_ICOV[2, 2] * v2 ** 2
                        + 2 * CMB_ICOV[0, 1] * v0 * v1
                        + 2 * CMB_ICOV[0, 2] * v0 * v2
                        + 2 * CMB_ICOV[1, 2] * v1 * v2)
                k = np.unravel_index(np.argmin(c_tot), c_tot.shape)
                chi2[i, j] = c_tot[k]
                h_best[i, j] = self.h_grid[k[0]]
        return {"chi2": chi2, "h_best": h_best, "alpha_p": alpha_p}


def profile_min(chi2, om_grid, ag_grid):
    ij = np.unravel_index(np.argmin(chi2), chi2.shape)
    prof_ag = chi2.min(axis=0) - chi2.min()
    return om_grid[ij[0]], ag_grid[ij[1]], chi2.min(), prof_ag


def interval(x, d, level=1.0):
    i = int(np.argmin(d))
    lo = hi = np.nan
    for k in range(i, 0, -1):
        if d[k - 1] >= level > d[k]:
            lo = np.interp(level, [d[k], d[k - 1]], [x[k], x[k - 1]])
            break
    for k in range(i, len(x) - 1):
        if d[k + 1] >= level > d[k]:
            hi = np.interp(level, [d[k], d[k + 1]], [x[k], x[k + 1]])
            break
    return x[i], lo, hi


def main():
    from data_io import load_cut_sample
    FIG_DIR.mkdir(exist_ok=True)
    bao = load_bao()
    df, cov = load_cut_sample()
    snp = SnProfiler(df, cov)
    fit = AnchorFit(bao, snp)

    print("=== sound-horizon machinery (self-calibrated at Planck ref) ===")
    print(f"  raw->cal factors: r_* x{CAL_STAR:.4f}, r_d x{CAL_DRAG:.4f}")
    print(f"  z_*(ref) = {z_star_hs(REF['ob'], REF['om_h2']):.1f}, "
          f"z_d(ref) = {z_drag_eh(REF['ob'], REF['om_h2']):.1f}")
    from_aubourg = 55.154 * np.exp(-72.3 * 0.0006 ** 2) / (
        REF["om_h2"] ** 0.25351 * REF["ob"] ** 0.12807)
    print(f"  r_d cross-check (Aubourg formula at ref): {from_aubourg:.2f} "
          f"vs calibrated target {REF['r_drag']:.2f} Mpc")

    om_grid = np.linspace(0.26, 0.38, 49)
    ag_grid = np.linspace(-0.04, 0.14, 91)

    print("=== control: LCDM (alpha_g = 0), all data except SH0ES ===")
    r0 = fit.chi2_grid(om_grid, np.array([0.0]), use_shoes=False)
    i0 = int(np.argmin(r0["chi2"][:, 0]))
    print(f"  Omega_m = {om_grid[i0]:.4f}, H0 = "
          f"{100 * r0['h_best'][i0, 0]:.2f}  (Planck: 0.3153, 67.36; "
          f"DESI DR2+BBN: 68.5)")
    h0_pred = 100 * r0["h_best"][i0, 0]
    t_lcdm = (SH0ES[0] - h0_pred) / SH0ES[1]
    print(f"  SH0ES tension at LCDM: ({SH0ES[0]} - {h0_pred:.2f}) / "
          f"{SH0ES[1]} = {t_lcdm:.1f} sigma (before glide freedom)")

    print("=== A: glide freedom WITHOUT the CMB anchor (SH0ES+BAO+BBN+shapes) ===")
    ra = fit.chi2_grid(om_grid, ag_grid, use_cmb=False)
    om_a, ag_a, c_a, prof_a = profile_min(ra["chi2"], om_grid, ag_grid)
    ra0 = fit.chi2_grid(om_grid, np.array([0.0]), use_cmb=False)
    relief_a = ra0["chi2"].min() - c_a
    ag_ha, lo_a, hi_a = interval(ag_grid, prof_a)
    print(f"  alpha_g = {ag_ha:+.4f} [{lo_a:+.4f}, {hi_a:+.4f}]; "
          f"H0(z=0) at best = {100 * ra['h_best'][np.argmin(ra['chi2'])//len(ag_grid), np.argmin(ra['chi2'])%len(ag_grid)]:.2f}")
    print(f"  chi2 relief from glide freedom: {relief_a:.1f} "
          f"(the anchors-without-CMB CAN be glided)")

    print("=== B: the full ladder (SH0ES+BAO+BBN+CMB+shapes) ===")
    rb = fit.chi2_grid(om_grid, ag_grid)
    om_b, ag_b, c_b, prof_b = profile_min(rb["chi2"], om_grid, ag_grid)
    rb0 = fit.chi2_grid(om_grid, np.array([0.0]))
    relief_b = rb0["chi2"].min() - c_b
    ag_hb, lo_b, hi_b = interval(ag_grid, prof_b)
    print(f"  alpha_g = {ag_hb:+.4f} [{lo_b:+.4f}, {hi_b:+.4f}]")
    print(f"  chi2 relief from glide freedom with the CMB watching: "
          f"{relief_b:.1f}")
    j105 = int(np.argmin(np.abs(ag_grid - 0.105)))
    print(f"  the anchor-reconciling alpha_g = 0.105: Delta chi2 = "
          f"{prof_b[j105]:.0f} (without CMB it was {prof_a[j105]:.1f})")

    print("=== C: tension accounting ===")
    rbn = fit.chi2_grid(om_grid, ag_grid, use_shoes=False)
    om_c, ag_c, c_c, prof_c = profile_min(rbn["chi2"], om_grid, ag_grid)
    ij_c = np.unravel_index(np.argmin(rbn["chi2"]), rbn["chi2"].shape)
    h0_c = 100 * rbn["h_best"][ij_c]
    print(f"  everything-but-SH0ES, glide free: alpha_g = {ag_c:+.4f}, "
          f"H0(z=0) = {h0_c:.2f}")
    print(f"  residual SH0ES tension with glide freedom: "
          f"({SH0ES[0]} - {h0_c:.2f}) / {SH0ES[1]} = "
          f"{(SH0ES[0] - h0_c) / SH0ES[1]:.1f} sigma")

    # ------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    ax = axes[0]
    ax.plot(ag_grid, prof_a, color="#2e7d32", lw=1.6,
            label="anchors without CMB\n(SH0ES+BAO/BBN+shapes)")
    ax.plot(ag_grid, prof_b, "k-", lw=1.8,
            label="full ladder (+CMB acoustic)")
    ax.axvline(0.105, color="#c2452f", ls="--", lw=1.2,
               label=r"anchor-reconciling $\alpha_g \approx 0.105$")
    ax.axvline(0.0122, color="#7b3fa0", ls=":", lw=1.2,
               label=r"CMB-label glide $0.0122$")
    ax.axhline(1, color="0.7", lw=0.7)
    ax.axhline(9, color="0.7", lw=0.7)
    ax.set_ylim(0, 40)
    ax.set_xlabel(r"$\alpha_g$ (late-time geometric glide)")
    ax.set_ylabel(r"$\Delta\chi^2$ (all else profiled)")
    ax.set_title("the CMB closes the glide escape")
    ax.legend(fontsize=7.5)
    ax = axes[1]
    d2 = rb["chi2"] - rb["chi2"].min()
    ax.contour(ag_grid, om_grid, d2, levels=[2.30, 6.18],
               colors="k", linewidths=(1.6, 0.9))
    d2a = ra["chi2"] - ra["chi2"].min()
    ax.contour(ag_grid, om_grid, d2a, levels=[2.30, 6.18],
               colors="#2e7d32", linewidths=(1.6, 0.9))
    ax.axvline(0.105, color="#c2452f", ls="--", lw=1.2)
    ax.set_xlabel(r"$\alpha_g$")
    ax.set_ylabel(r"$\Omega_m$")
    ax.set_title("green: without CMB; black: with CMB")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "anchor_ladder.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG_DIR / 'anchor_ladder.png'}")

    lines = ["alpha_g,dchi2_noCMB,dchi2_full"]
    for j, ag in enumerate(ag_grid):
        lines.append(f"{ag:+.5f},{prof_a[j]:.2f},{prof_b[j]:.2f}")
    (FIG_DIR / "anchor_ladder.csv").write_text("\n".join(lines))
    print(f"wrote {FIG_DIR / 'anchor_ladder.csv'}")


if __name__ == "__main__":
    main()
