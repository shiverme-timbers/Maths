"""Flat-LCDM distance modulus and the analytic GLS machinery.

The key simplification exploited throughout: at fixed Omega_m the Hubble
constant enters mu only as an additive offset -5*log10(H0), so all fits are
linear-Gaussian and solved in closed form (no grids, no MCMC).
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular

C_KM_S = 299792.458  # speed of light, km/s
H0_REF = 70.0        # arbitrary reference; results are independent of it


def efunc(z, omega_m):
    """Dimensionless Hubble rate E(z) for flat LCDM."""
    return np.sqrt(omega_m * (1.0 + z) ** 3 + (1.0 - omega_m))


def comoving_integral(z_hd, omega_m, n_nodes=80):
    """Integral of dz/E(z) from 0 to each z_hd via Gauss-Legendre quadrature.

    Vectorized over the supernova sample; n_nodes=80 gives ~1e-12 relative
    accuracy over z<2.5, far below any statistical error here.
    """
    z_hd = np.atleast_1d(np.asarray(z_hd, dtype=float))
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    # map nodes from [-1, 1] to [0, z] per object
    zz = 0.5 * np.outer(z_hd, x + 1.0)
    return 0.5 * z_hd * np.sum(w / efunc(zz, omega_m), axis=1)


def mu_model(z_hd, z_hel, omega_m, h0=H0_REF):
    """Model distance modulus: mu = 5 log10[(1+zHEL) (c/H0) Int] + 25, Mpc."""
    dl = (1.0 + z_hel) * (C_KM_S / h0) * comoving_integral(z_hd, omega_m)
    return 5.0 * np.log10(dl) + 25.0


def gls(X, y, cov):
    """Generalized least squares via Cholesky whitening.

    Returns (beta, param_cov, chi2).  Whitening: with C = L L^T, solve the
    triangular systems so X_w = L^{-1} X and y_w = L^{-1} y; then the GLS
    estimate is the OLS estimate on the whitened system.
    """
    X = np.atleast_2d(X)
    if X.shape[0] != len(y):
        X = X.T
    L, lower = cho_factor(cov, lower=True)
    Xw = solve_triangular(L, X, lower=True)
    yw = solve_triangular(L, y, lower=True)
    fisher = Xw.T @ Xw
    param_cov = np.linalg.inv(fisher)
    beta = param_cov @ (Xw.T @ yw)
    resid = yw - Xw @ beta
    chi2 = float(resid @ resid)
    return beta, param_cov, chi2


def fit_h0_offset(df, cov, omega_m=0.334):
    """Constant-H0 GLS fit.  Analytic: one-parameter offset in mu.

    Residual model: mu_obs - mu_ref = 5 log10(H0_ref/H0) * 1.
    """
    r = df["MU_SH0ES"].to_numpy() - mu_model(
        df["zHD"].to_numpy(), df["zHEL"].to_numpy(), omega_m
    )
    X = np.ones((len(r), 1))
    beta, pcov, chi2 = gls(X, r, cov)
    h0 = H0_REF * 10.0 ** (-beta[0] / 5.0)
    sigma_h0 = h0 * np.log(10.0) / 5.0 * np.sqrt(pcov[0, 0])
    dof = len(r) - 1
    return {"H0": h0, "sigma_H0": sigma_h0, "chi2": chi2, "dof": dof,
            "chi2_dof": chi2 / dof}


def fit_glide(df, cov, omega_m=0.334):
    """Joint (H0, alpha) GLS fit for H0(z) = H0 (1+z)^(-alpha).

    The glide shifts mu by +5 alpha log10(1+z); with the design
    X = [-1, 5 log10(1+zHD)] the first parameter is b1 = 5 log10(H0/H0_ref)
    so that corr(b1, alpha) = corr(H0, alpha) directly.
    """
    z_hd = df["zHD"].to_numpy()
    r = df["MU_SH0ES"].to_numpy() - mu_model(z_hd, df["zHEL"].to_numpy(), omega_m)
    X = np.column_stack([-np.ones_like(z_hd), 5.0 * np.log10(1.0 + z_hd)])
    beta, pcov, chi2 = gls(X, r, cov)
    # with the -1 column, beta[0] = 5 log10(H0/H0_ref): note the + sign below
    h0 = H0_REF * 10.0 ** (beta[0] / 5.0)
    sigma_h0 = h0 * np.log(10.0) / 5.0 * np.sqrt(pcov[0, 0])
    alpha, sigma_alpha = beta[1], np.sqrt(pcov[1, 1])
    corr = pcov[0, 1] / np.sqrt(pcov[0, 0] * pcov[1, 1])
    dof = len(r) - 2
    return {"H0": h0, "sigma_H0": sigma_h0, "alpha": alpha,
            "sigma_alpha": sigma_alpha, "corr_H0_alpha": corr,
            "chi2": chi2, "dof": dof, "chi2_dof": chi2 / dof,
            "beta": beta, "param_cov": pcov}
