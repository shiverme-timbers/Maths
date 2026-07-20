# LOG — methodological decisions, in order

## Phase 0 — setup
- Remote Linux container (the analysis is platform-independent Python; the
  original spec assumed macOS). python3.11 venv; numpy 2.4.6, scipy 1.17.1,
  matplotlib, pandas, pytest.
- Raw data NOT committed to git (33 MB covariance). `make data` re-downloads
  and byte-verifies (DAT 579,283 B; COV 33,284,960 B). Both verified on
  2026-07-19 from PantheonPlusSH0ES/DataRelease@main.
- Covariance symmetrized as (C + C^T)/2; measured max asymmetry ~3e-8 mag^2
  (ASCII truncation), loader hard-fails above 1e-6.

## Phase 1 — reproduce
- Cuts: IS_CALIBRATOR==0 AND zHD>0.023 -> exactly 1371 SNe (asserted).
- Model: flat LCDM, Omega_m=0.334 fixed, mu = 5 log10[(1+zHEL)(c/H0)
  Int_0^zHD dz/E(z)] + 25, distances in Mpc, c=299792.458 km/s.
  Quadrature: 80-node Gauss-Legendre per SN; doubling nodes changes the
  integral by <2e-15 (audit check).
- GLS is fully analytic: H0 enters mu only as -5 log10(H0), so both the
  constant fit and the (H0, alpha) glide fit are linear in the parameters.
  Cholesky-whitened least squares, no grids anywhere.
- Sign convention for the glide design X = [-1, 5 log10(1+zHD)]: the first
  parameter is then b1 = 5 log10(H0/H0_ref), which makes corr(b1, alpha) =
  corr(H0, alpha) = +0.82 as in the verified targets.
- DECISION (interpretation of the verified targets): the target pair
  H0 = 73.42, sigma_H0 = 0.26 is matched dead-center (73.4228 +/- 0.2572)
  by the JOINT fit's marginalized H0 — i.e. the z->0-anchored H0 — while
  the one-parameter constant-offset fit gives the depth-averaged
  73.350 +/- 0.146. Both are pinned in tests: the 73.42/0.26 gate runs on
  the joint fit; the constant fit is a characterization test at 73.35/0.146.
  The sigma ratio is exactly the degeneracy inflation 1/sqrt(1-0.822^2).
- Redshift-convention robustness scan (constant fit): using zHD instead of
  zHEL in the (1+z) prefactor shifts H0 by -0.010; using zCMB by -0.021.
  Negligible vs sigma; convention as specified (zHEL prefactor, zHD in the
  integral) matches all verified targets.
- Cumulative-bin ladder: z_max in {0.05, 0.07, 0.10, 0.15, 0.20, 0.30,
  0.40, 0.60, 0.80, 1.20, 2.30}, chosen to span the sample roughly evenly
  in coverage; each rung is an independent constant-H0 GLS on the
  covariance submatrix.

### Phase 1 audit (three most likely failure modes, cheapest tested)
1. Quadrature error in the distance integral — TESTED (cheapest):
   80 vs 200 nodes shifts integrals by <2e-15. Ruled out.
2. Covariance row/column misalignment with the catalog — checked
   indirectly: diag(cov) correlates with MU_SH0ES_ERR_DIAG^2 (r=0.50; not
   1.0 because ERR_DIAG folds intrinsic scatter and vpec error with
   different bookkeeping), and every verified target (including the
   diag-only variant at 73.25) is reproduced, which requires row-aligned
   indexing. Residual risk low.
3. Wrong redshift in the prefactor vs integral — TESTED via the
   4-convention scan above; shifts are <0.03 km/s/Mpc, conclusions immune.

## Phase 2 — extensions
- Omega_m profile: alpha refit on a 25-point grid over [0.28, 0.40];
  mu_ref recomputed exactly at each grid point (no Taylor expansion).
- Joint (H0, Omega_m, alpha): Omega_m is the only nonlinear parameter, so
  we profile the analytic 2-parameter GLS over a fine Omega_m grid and read
  off the minimum and the Delta-chi2=1 interval; the (H0, alpha) covariance
  at fixed Omega_m comes from the GLS, and the Omega_m degeneracy is
  reported from the profile curvature.
- Jackknife: drop one IDSURVEY at a time, refit the joint glide with the
  full covariance submatrix. "Shift" is quoted in units of the full-sample
  sigma_alpha = 0.0153; flag > 0.5 sigma.
- Sky dipole: residuals from the joint glide fit, design
  X = [1, nx, ny, nz] with n the unit vector from RA/DEC (equatorial ->
  Cartesian), full-covariance GLS. Direction error propagated from the
  Cartesian parameter covariance by linearization; amplitude significance
  also given as Delta-chi2 between dipole and monopole-only models.
- Fisher forecast: new objects assumed independent (diagonal sigma_mu),
  added to the existing whitened Fisher matrix of the 1371-SN sample;
  z-distribution uniform in log(1+z) over [3, 10] (a placement scan is
  included); solve for N(sigma_mu) reaching marginalized sigma_alpha=0.004.

### Phase 2 findings recorded
- chi2(Omega_m) span over [0.28, 0.40] is 0.26 -> joint fit reported as
  "unconstrained" rather than quoting a sham edge minimum + curvature.
- Jackknife flags: IDSURVEY 10 (+0.70 sigma) and IDSURVEY 100 (-0.62
  sigma with only 16 SNe). Codes reported without names: the catalog has
  no survey-name column and we do not guess mappings.
- Dipole reported in equatorial coordinates (the frame of the RA/DEC
  columns); Delta-chi2=2.3/3dof, null.

### Phase 2 audit (three most likely failure modes, cheapest tested)
1. RA/DEC -> unit vector convention error in the dipole — TESTED
   (cheapest): synthetic 0.05 mag dipole at (RA 200, DEC -30) injected
   into MU_SH0ES and recovered to 4 decimals in amplitude and direction;
   coordinate ranges verified from the file (RA [0.9, 359.9], DEC
   [-62.7, 84.7]). Ruled out.
2. Jackknife covariance submatrix misindexing — same np.ix_ path already
   validated by Phase 1's verified-target reproduction; additionally the
   20 jackknife n_dropped sum to exactly 1371 (tested).
3. Fisher forecast optimism (independence + shared-offset assumptions) —
   structural, not testable from this data; stated prominently in
   RESULTS.md and the forecast is graded demonstration-grade.

## Phase 3 — Everpresent Lambda
- Units: 8*pi*G/3 = 1, a_today = 1, H_today(LCDM ref) = 1. Matter fixed:
  rho_m = Om0 * a^-3 with Om0 = 0.334 (same as Phase 1/2).
- State: ln a from ln(1e-3) to 0, fixed step dlna = 2e-3 (3454 steps).
  4-volume V(t) = integral of a^3 dt (comoving 4-volume per unit comoving
  3-volume; overall normalization is absorbed into mu). S random walk with
  dS = xi sqrt(dV), xi ~ N(0,1) per step; rho_L = mu_amp * S / V.
- Seeded at V=0: S=0; rho_L defined 0 until V>0 (first step).
- Collapse guard: if rho_m + rho_L <= 0 the realization is flagged
  "crunch" and excluded from w_eff statistics (counted and reported).
- w_eff(z) = -1 - (1/3) dln|rho_L|/dln a, computed by centered finite
  difference in ln a; undefined within 3 steps of a sign flip of rho_L
  (masked). (w0, wa) per realization: least-squares fit of w_eff(a) =
  w0 + wa(1-a) over z in [0, 3] on unmasked points (>=50% coverage
  required, else excluded from the DESI-band statistic).
- DESI band: w0 = -0.75 +/- 0.10, wa = -0.86 +/- 0.40 (the representative
  band from the task spec; treated as a 1-sigma box). "Threading" = both
  parameters inside their 1-sigma intervals simultaneously. Network fetch
  of the DESI DR2 paper was not attempted from this container; the spec
  band is used and labeled as such in RESULTS.md — no citation is invented.
- 1000 realizations per mu_amp on a log grid mu_amp in {0.01 ... 3}.
- REVISION during implementation: the walk is seeded with its analytic
  matter-era pre-history (V0 = (2/9) a0^4.5 / sqrt(Om0), S0 ~ N(0,
  sqrt(V0))) instead of V=S=0. Without this, the first-step rho_L ~
  mu/sqrt(dV_first) is a pure resolution artifact (continuum S/V is
  singular at V=0). Physical outputs changed little, confirming a0=1e-3
  is early enough, but the seeding removes the formal dlna-dependence of
  the initial condition.
- DESI numbers: direct fetch of arXiv:2503.14738 blocked by the proxy
  (HTTP 403); web search on 2026-07-19 confirmed the paper and returned
  DR2+CMB+Pantheon+ w0 = -0.838 +/- 0.055, wa = -0.62 +0.22/-0.19, used
  as a cross-check box alongside the spec band. No contour files were
  obtainable; rectangles used and the approximation stated.

### Phase 3 audit (three most likely failure modes, cheapest tested)
1. Step-size dependence — TESTED (cheapest): dlna in {4e-3, 2e-3, 1e-3}
   leaves crunch fraction (0.63/0.62/0.66) and Omega_L median
   (0.554/0.550/0.574) stable; flip counts grow as 1/sqrt(dlna) exactly
   as a random walk must, so the count is reported with that caveat.
2. Start-time artifact — TESTED via the pre-history seeding revision.
3. w0/wa estimator bias — TESTED: synthetic CPL rho_L with w0=-0.75,
   wa=-0.86 recovered to 3-4 decimals through the same code path.

## Phase 4 — curved 1+1 Ledger prototype
- Conformal reduction: 1+1 FRW ds^2 = a(eta)^2(-deta^2+dx^2); massless
  Dirac is conformally invariant, the mass term picks up a(eta):
  effective mass m_eff(eta) = a(eta) m0. The Lambda-sweep dS->AdS->dS is
  modeled as m_eff(eta) crossing zero (sign sweep), the direct analog of
  the flat-space Ledger toy's vacuum sign-flip.
- Lattice: staggered/Wilson-free naive 1+1 Dirac in momentum space per
  mode k (translation invariance retained), two-level Landau-Zener
  structure per k at each crossing; parity pairing k <-> -k enforced
  exactly, so the parity-even ledger cancellation is testable to machine
  precision, as in the flat toy.
- Parity violation quantified by a k-odd Wilson-like term delta*sin(k)
  added to the mass channel; transfer per crossing measured against the
  Landau-Zener prediction P = exp(-pi m_perp^2 / v).
- Numerics: interaction picture (dynamic z-phase removed analytically),
  RK4 vectorized over modes, tanh sweep (adiabatic wings -> exponential
  window convergence); initial/final states are exact adiabatic
  eigenvectors rotated into the interaction frame.
- BUG CAUGHT during development: lower-branch eigenvector was initially
  (-(e+m), Delta) instead of (Delta, -(e+m)); the flat LZ control gate
  exposed it immediately. Recorded as evidence for keeping analytic
  controls in front of every physics claim.
- FINDING: with the first curved background (a_dip, chosen so a'(0)=0
  for a clean rescaling test), parity-violation leakage vanished at
  linear order: v' = a'M' + aM'' = 0 at the crossing kills the +/-k
  rate split. Linear leakage needs BOTH delta_pv != 0 AND v'(eta_c) != 0;
  the ledger experiment therefore uses a tilted background a_tilt with
  a'(0) = eps/tau. On a_dip the effect is O(delta^2) and tiny.

### Phase 4 audit (three most likely failure modes, cheapest tested)
1. Integrator error masquerading as physics — TESTED (cheapest): step
   doubling shifts P by 2.1e-7, window +50% by 4.0e-9; the 6.6e-6
   deviation from the LZ formula at Delta=0.5 is the physical
   finite-(Delta/m0)^2 Demkov-Kunike-type correction, not noise.
2. Machine-zero N5 trivially true (e.g. no transfer happening) — checked:
   mean transfer 0.83 in the same run; delta_pv != 0 breaks the zero
   linearly as predicted.
3. Eigenvector/projection convention error — one instance actually
   occurred and was caught by the flat LZ gate (see BUG above); the gate
   is now a permanent test.

## Phase 5 — paying the debts (3+1 sum, calibration Fisher, optimal design)
- 3+1 mode sum: continuum dispersion Delta = k (not lattice sin k), modes
  on [0.02, 3.0], 80-point trapezoid; k_max chosen where P < 1e-6, tail
  bounded analytically at 3e-6 of the integral.
- Closed forms derived before running: single crossing
  n = v^{3/2}/(8 pi^3) per dof from int k^2 e^{-pi k^2/v} dk / (2 pi^2);
  double crossing phase-averaged <P2> = 2P(1-P) gives
  n = (v^{3/2}/4 pi^3)(1 - 2^{-3/2}). Numerics: 1.0002 and 1.046 of the
  forms respectively — the 4.6% excess is coherent Stueckelberg
  interference, resolved by the integrator, and reported as physics.
- Backreaction ratio uses rho_pumped = m0*n (late-time quanta
  non-relativistic) and rho_drive = M'(eta_c)^2/2 with unit-normalized
  condensate; the ratio's absolute value is convention-dependent, its
  sqrt(m0 tau) scaling is not. Stated as such.
- Calibration Fisher: third parameter c (shared anchor offset) with
  Gaussian prior sigma_cal; population design moments for anchors
  uniform in log(1+z) on [3, 10] (checked against an explicit random
  45-draw: 0.5% agreement). sigma_cal = 0 exactly reproduces the Phase
  2d N = 45.
- Single-z floor computed with N/sigma^2 = 1e12 (numerically infinite);
  floor at sigma_cal = 0.02, z* = 10 is 0.00411 > target 0.004 — the
  blocking statement is robust to the 3e-4 test tolerance.
- alpha-information density: profiled information
  I = F_aa - F_ab^2/F_bb per z_max cut, full covariance submatrices.
- docs/immutability.md: layer audit; the parity-ledger bit-exactness
  argument relies on rounding symmetry fl(-x op -y) = -fl(x op y) for
  round-to-nearest-even, which holds because IEEE-754 rounding is
  symmetric about zero; the residual -9e-16 in N5 is final-reduction
  summation order, not pairwise error.
- Executable immutability: test_h0ref_invariance (GLS H0 identical to
  <1e-9 for H0_ref in {60, 70, 85}).

### Phase 5 audit (three most likely failure modes, cheapest tested)
1. Mode-sum truncation — TESTED (cheapest): analytic tail 3.2e-6.
2. Population-moment approximation for anchors — TESTED: explicit
   finite draw agrees to 0.5%.
3. Backreaction normalization convention — structural; the
   convention-independent statement (scaling, order unity at the tested
   point) is separated from the convention-dependent one in RESULTS.md.

## Phase 6 — free exploration (coupled sweep, glide dipole, closure)
- 6a coupled sweep: mean-field, Schroedinger picture (interaction
  picture abandoned since M is now dynamical), RK4 h=0.002 over
  eta in [0, 60], 80 modes, 3+1 measure. Source normal-ordered against
  the instantaneous adiabatic vacuum via Feynman-Hellmann
  <sigma_z>_vac = -M/omega, which renders it UV-finite. The conserved
  E = M'^2/2 + g sum w (<H>+omega) was DERIVED before implementation
  (three-term cancellation checked analytically) and is the audit.
- v_c diagnostic initially grabbed the wrong crossing at strong
  coupling (argmin|M| lands on a trapped oscillation with M'<0, giving
  complex M_max predictions); fixed to the first upward zero crossing.
- g grid {0, 3, 5, 10, 30}: g=1 turns around only outside the eta
  window (M_max ~ 88 predicted) and its large-|M| phases dominate the
  RK4 error budget, so it was dropped rather than paid for.
- Moduli-trapping citation verified by web search 2026-07-19
  (arXiv:hep-th/0403001, JHEP 05 (2004) 030) before being cited.
- 6b alpha-dipole: design [-1, gamma, gamma*n]; monopole alpha shifts
  +0.0053 -> +0.0071 under dipole marginalization (expected, correlated
  parameters); dipole null at dchi2=1.0/3dof.
- 6c closure: exact noise-free GLS pushforward; realization H(z) from
  the stored rho_L history on z<3 (covers all SN redshifts, max 2.26);
  reference is flat LCDM Om=0.334. Overall H0 scale absorbed by the
  offset column, so no per-realization normalization is needed.
- The integrator's crunch guard runs before each rho_L update, leaving
  the final stored row unchecked; survivors one step from crunching
  today (1 at mu=0.3) are excluded and reported.
- Conditioning decision: the meaningful test conditions on
  Omega_L(today) in [0.60, 0.75] FIRST (else the fitter just reports
  the matter-only mismatch of low-Omega_L realizations, alpha ~ -0.38).
- Shape-power audit: after removing the best-fit glide, residual model
  shape is Delta-chi2 median 374 (min 39) in Pantheon+ covariance
  units, so the 0/96 glide rejection is a LOWER bound on the true
  rejection.

### Phase 6 audit (three most likely failure modes, cheapest tested)
1. 6a integrator drift — TESTED via the derived invariant: <= 2.9e-4
   of the kinetic scale across couplings; exactly 0.0 in the g=0
   control (which also reproduces the linear sweep to 1e-9).
2. 6c glide-compression optimism — TESTED: residual shape power
   Delta-chi2 >= 39 for every conditioned realization; rejection is
   conservative.
3. 6c small conditioned samples at mu = 0.1, 1.0 (n = 4, 2) — stated;
   the headline is pinned exclusively to the n = 96 sample at mu = 0.3.

## Phase 7 — the volume exponent
- Family rho_L = A V^-p, A fixed by Omega_L(1) = 1 - Om via fixed-point
  iteration (6 sweeps; V depends on A only through H, converges to
  <1e-12). Flatness maintained by construction; H0 profiled analytically
  in the GLS, so only the SHAPE of the distance-redshift relation is
  fit.
- p-grid [-0.10, 0.60] x 141 (widened to [-0.35, 0.60] for the Om
  robustness scans after the Om=0.40 minimum fell off the narrow grid).
- BUG CAUGHT AND FIXED: the lna grid overshoots a=1 by one step, so the
  cumulative distance integral started at z = -2e-4 instead of 0. This
  added a constant to I(z) worth ~1% at z=0.023 (0.017 mag) and ~nothing
  at high z — i.e., a fake glide-shaped tilt. Exposed by the chi2(p=0)
  == Phase-1-constant-fit regression gate (1211.8 vs 1209.8); fixed by
  anchoring I at exactly z=0. p_hat moved -0.044 -> -0.009. Lesson
  logged: EVERY new distance pipeline must reproduce a known chi2 before
  its numbers are believed.
- Smoothed stochastic variant: exponential memory in lna with timescale
  f_s e-folds; equilibrium initialization rho_s(t0) = rho_inst(t0).
  Tracking-stability bound derived analytically: quasi-static solution
  rho_s ~ rho_i / (1 - (9/4) f_s) requires f_s < 4/9 in the matter era;
  beyond it the memory term decays as a^(-1/f_s), slower than matter,
  and Omega_L -> 1 (confirmed numerically: median 1.000 at f_s = 2).
- Sign conventions: p > 0 means Lambda decays as V grows; w_eff = -1 +
  (p/3) dlnV/dlna, identity verified to 2e-13 (test-gated).

### Phase 7 audit (three most likely failure modes, cheapest tested)
1. Distance-pipeline bias — TESTED (and a real bug found): chi2(p=0)
   must equal the Phase 1 constant-offset chi2; gate now permanent.
2. w_eff/background inconsistency — TESTED: exact identity to 2e-13.
3. Omega_m degeneracy sold as a measurement — handled by reporting
   p_hat(Om) explicitly (+0.087 / -0.009 / -0.16 at 0.28 / 0.334 /
   0.40) and pinning only the Om-stable exclusion (>15 sigma) in tests.

## Phase 8 — the OU reduction
- Derivation order: the reduction (x = S/sqrt(V), tau = ln V, Ito ->
  OU with theta = 1/2) was written down FIRST, its three consequences
  derived on paper (Sheppard flip law, Dirichlet eigenvalue 1/2 for the
  mortality exponent, Rayleigh Yaglom limit), and only then tested
  against the integrator. The first test used the EXISTING Phase 3
  production output (103.4 flips at mu = 0.01) against the formula's
  104.2 with zero adjustments: 0.8 sigma.
- run_future extends the Phase 3 discretization unchanged into a > 1;
  no new modeling choices, so agreement tests the theorems, not tuning.
- Mortality fit window: last 4 tau-units with >= 30 survivors per bin;
  slope at two depths (-0.450 at lna_end = 3, -0.478 at 4) approaches
  -1/2 from below as the absorbing boundary b(tau) ~ (Om/mu) a^-3
  sqrt(V) recedes -- the direction of approach is itself a prediction.
- Yaglom sample at lna = +4: n = 167 of 400,000; KS 0.048 vs Rayleigh
  (5% critical value at that n is 0.106); mean 1.326 vs sqrt(pi/2) =
  1.253, converging from above (finite-b bias, as expected: universes
  that survived the b > 0 epochs are biased high).
- Novelty claim scoped: ingredients classical (Ito/Lamperti, OU
  spectra, Sheppard 1899, Yaglom); the application to Everpresent
  Lambda appears new; literature access from this container is limited
  and the caveat is stated in RESULTS.md and docs/ou_reduction.md.

### Phase 8 audit (three most likely failure modes, cheapest tested)
1. SDE discretization error — TESTED (cheapest and harshest): absolute
   flip counts at three resolutions probe the discrete process's
   autocorrelation directly; pulls +0.4/+0.1/+0.3 sigma.
2. Mortality fit-window sensitivity — TESTED at two depths; monotone
   approach to -1/2 in the predicted direction.
3. Non-stationarity from seeding or backreaction — TESTED: Var(x) = 1
   preserved through the full run at mu = 0.01 (gate), and the Phase 3
   seed is exactly the OU stationary law.

## Phase 9 — the Weber backbone
- Derivation: psi = e^{x^2/4} phi maps the killed-OU eigenproblem to the
  Weber equation phi'' + (2 lambda + 1/2 - x^2/4) phi = 0; absorbing at
  -b gives D_{2 lambda}(-b) = 0. Verified lambda(0) = 1/2 to 1e-12 and
  the perturbative slope 1/sqrt(2 pi) to 5 digits.
- BUG CAUGHT: first FP stencil used x +/- dx instead of x in the drift
  off-diagonals — a constant spurious advection of 1/4 per off-diagonal
  that sent the survival slope to +0.02. Exposed immediately by the
  known tail target; fixed, slope -0.4813.
- Discrete-monitoring mismatch identified and corrected with the
  Broadie-Glasserman-Kou barrier shift beta*sqrt(dtau), beta =
  -zeta(1/2)/sqrt(2 pi) = 0.5826 (imported from barrier-option pricing;
  parameter-free).
- Comparison axis fixed mid-phase: plotting survival against mean-alive
  tau distorts the sparse tail (measured slope -0.40 artifact); the
  measured curve now uses exact per-realization tau_death. With 400k
  realizations the measured tail slope (-0.4776) reproduces Phase 8's
  independent -0.4779.
- Attribution decomposition: reduced-OU-on-schedule vs FP+BGK RMS 0.14;
  vs cosmological MC RMS 0.54 -> dominant residual is the mean-field
  single-b(tau) approximation. Mechanism recorded: near-crunch universes
  expand slower, gain more 4-volume, deepen their own boundary
  (stabilizing feedback). Exact joint (x, V) 2-D FP posed as follow-up.

### Phase 9 audit (three most likely failure modes, cheapest tested)
1. FP stencil/solver error — TESTED (and a real bug caught, above);
   machinery pinned against reduced-OU Monte Carlo at RMS 0.14.
2. Tail-window statistics — TESTED: 100k-realization runs scatter the
   measured tail slope by ~0.05 (observed -0.40 vs -0.48 across runs);
   comparisons use 400k and the gate tolerance reflects the scatter.
3. Root-finder missing the smallest Weber zero — guarded by scanning
   nu on a fine grid before brentq and by the exact lambda(0) = 1/2 and
   odd-Hermite spectrum checks.

## Phase 10 — light-cone Model 1
- V_lc computed in O(1) per step by expanding chi^3 into four running
  moments M_k = int a^3 eta'^k dt'; cancellation in eta^3 M0 - 3 eta^2
  M1 + 3 eta M2 - M3 loses ~2-3 digits of 16 (harmless, checked against
  the closed form).
- Derived before running: I = int u^2 (1-u^{1/3})^3 du = 1/660,
  V_lc = (3 pi/55) t^4, b = (4/9) sqrt(3 pi/55)/mu = 0.18398/mu.
- RECURRENCE OF THE PHASE 3 BUG CLASS: first run had V_lc = 0 at
  A_START (no pre-history) -> first-step rho_L ~ mu/sqrt(dV) killed all
  200k realizations. Fixed by closed-form moment seeding (M_k =
  3^k C^{3-k} t^{3+k/3}/(3+k/3)), asserted against L1 at 1e-10. The
  lesson is now structural: ANY volume-driven noise integrator must be
  seeded with its analytic pre-history.
- Radiation omitted; start at a = 2.9e-4. ADGS alpha-to-mu
  normalization not calibrated; structural comparison only.
- Mortality: mu=0.25 rate -1.501 vs -6 lambda = -1.447 (4%); mu=0.1
  rate -0.186 vs -0.343: self-moat feedback (persistent, since b never
  recedes). Mean-field is an upper bound on mortality at low mu.
- QSD: KS 0.044 in bulk (n=43k); viability window is tail-dominated and
  backreaction-enhanced ~15x over QSD (0.060 vs 0.004) — reported as a
  feature of the model, not hidden as an error.
- Two-pass history trick for closure memory: identical RNG replay, with
  history stored only for the viable-survivor columns.
- Reconciliation recorded: glide pass rate 5.3% (light-cone) vs 0/96
  (comoving); Phase 6c scope note updated via docs/prior_art.md and
  docs/lightcone_model1.md.

## Phase 15 — the CPL ladder
- Background: CPL rho_DE = (1+z)^{3(1+w0+wa)} exp(-3 wa z/(1+z)),
  integrated exactly below z_t = 10, dropped above (DE/matter < 0.2%
  there for the relevant region; common-mode absorbed by a NEW closure
  calibration CAL15 = 1.0033 for the z_t = 10 leg split; gate: prior
  chi2 < 0.1 at the Planck reference). Radiation omitted below z_t
  (0.16% in 1/H at z = 10, parameter-dependent part ~1e-4 of D_M).
- SN side reuses the Phase 12 whitened machinery verbatim (same L, Xw,
  P), CPL distances by per-object Gauss-Legendre; reduction gate at
  (-1, 0) to 1e-6.
- Validation: no-SH0ES drift-frozen best fit (-0.84, -0.60) vs
  published DESI DR2+CMB+Pantheon+ (-0.838, -0.62) — the pipeline
  reproduces the state of the art dead-on before any new claim is made.
- Finding-1 rescope recorded: SN chi2 span in the CPL cube 236
  (drift frozen) vs 17.7 (drift free) — 13x, not total silence; the
  total silence of Phase 14 is exact only for the tilt direction. The
  DE verdict moves 5.35 -> 4.31 when drift is freed: the no-drift
  assumption is worth ~1 chi2 unit of dark-energy evidence, and the
  drift-immune residual lives elsewhere in the plane.
- Chimera recorded: SH0ES + drift freedom flips the best fit to
  phantom (w0 = -1.08, wa = 0, H0 = 70.5) vs thawing without SH0ES —
  the tension and the DE hint deform w(z) in OPPOSITE directions;
  combined fits manufacture a solution neither dataset prefers.
- Grids: outer (Om 17, w0 31, wa 23), inner h step 5e-4 (the Phase 13
  scalloping lesson applied from the start), ob 69.

### Phase 15 audit (three most likely failure modes, cheapest tested)
1. CPL pipeline error — TESTED: exact (-1, 0) reduction + closure gate.
2. Disagreement with the state of the art — TESTED: published DESI
   point reproduced (gate window generous, agreement exact to grid).
3. Over-claiming the Phase 14 silencing — handled: residual 17.7
   measured and the claim rescoped in RESULTS.md.

## Phase 14 — signal ownership audit
- One fixed audit grid (Om [0.28, 0.34] x 13, alpha_g [0, 0.032] x 17)
  for every drop; the all-data reference is recomputed on that grid
  (alpha_g = +0.014, dchi2(0) = 7.13 vs 7.5 on the finer Phase 13
  grid) so shifts are apples-to-apples. The no-CMB ablation saturates
  the alpha_g cap by construction (it is Phase 13 branch A) — labeled,
  not extended, since only its ownership role matters here.
- AnchorFit reused with .bao / .snp swapped per drop (tables are
  data-independent and built once). SN jackknife: covariance
  submatrices via np.ix_, one Cholesky per survey.
- KEY CHECK before believing "SN inert": the same wiring with
  alpha_p frozen carries dchi2 span 14.0 across the audit grid (vs
  0.14 with drift freedom; 0.009 along alpha_g at fixed Om). The
  flatness is the exact tilt degeneracy (the glide's mu-projection IS
  the drift shape), not dead code. Gate pins the >20x ratio.
- Prior-art scope for Finding 1: SN magnitude-evolution vs dark-energy
  degeneracy is an old debate (Tinsley-era through current
  Pantheon+/DES-SN5YR calibration disputes); the contribution is the
  exact quantification inside a fully anchored ladder, and the scoped
  statement that drift freedom specifically destroys the Omega_m
  leverage (Phase 2a) through which SN power w0wa-type fits.

### Phase 14 audit (three most likely failure modes, cheapest tested)
1. "SN inert" from a wiring bug — TESTED: alpha_p-frozen contrast on
   identical wiring (ratio gate > 20x).
2. Tracer-block indexing — TESTED: blocks partition rows 0-12 exactly.
3. Cross-grid reference drift — handled: reference on the audit grid
   itself, pinned to the Phase 13 characterization window.

## Phase 13 — the anchor ladder
- Imports pinned by search 2026-07-20 (full texts proxy-blocked;
  values cross-confirmed across snippets): Aubourg+15 r_d formula
  (55.154, exponents 0.25351/0.12807, nu term -72.3(..+0.0006)^2, rms
  0.05% vs Planck chains); BBN omega_b = 0.02218 +/- 0.00055
  (Schoeneberg 2024, the DESI DR2 choice); Planck 2018 distance priors
  R = 1.750235 +/- 0.00464, l_A = 301.4707 +/- 0.090, omega_b =
  0.02235976 +/- 0.00015, corr (0.46, -0.66, -0.33) (Chen-Huang-Wang
  2019 LCDM column; sigmas cross-checked against the 1912.04921
  recomputation R = 1.7477 +/- 0.0041, l_A = 301.74 +/- 0.08);
  SH0ES 73.04 +/- 1.04 (Riess+2022 baseline).
- Sound horizons by direct integration (log grid to 1e8) with
  Hu-Sugiyama z_* and EH98 z_d; the EH98 z_d convention (1021 at ref,
  vs CAMB's ~1060) is absorbed by calibration: r_d scaled to 147.09 at
  the reference and then TESTED by the DESI+BBN control; r_* scaled by
  CLOSURE so that this pipeline's own D_M(z_*) at the Planck reference
  reproduces l_A exactly (gate: chi2_CMB(Planck point) = 0.07; R lands
  at 0.1 sigma untouched).
- Late-time-only glide: deformation active at z <= z_t = 3 (all data),
  standard above; early universe unmodified. D_M(z_*) = low leg
  (E-units, /h) + tabulated high leg (H/100 units, h-free) F(om_h2,ob)
  + ol_h2 * G(om_h2) (first-order DE correction, checked < 2e-4).
- BUG CAUGHT (units): first run scaled the high leg by 1/h as well ->
  D_M wrong by ~h^-0.7, fits driven to grid corners (Om=0.38, H0=80).
  Exposed within minutes by the Planck-point closure check — which is
  precisely why the closure gate exists and is now permanent.
- ARTIFACT CAUGHT (scalloping): h-grid step 0.002 made the profiled
  chi2(alpha_g) sawtoothed, faking intervals like [0.0176, 0.0210]
  around a 2.7-sigma bump. Diagnosed by printing the profile (visibly
  non-parabolic), fixed with step 5e-4. Lesson: profiled-out grids must
  be finer than the curvature scale of the statistic they feed.
- Inner profiling (h, omega_b) by dense grids; (Omega_m, alpha_g) outer
  grid; SN nuisances profiled per (Omega_m, alpha_g) as in Phase 12.
- Branches reported: control (LCDM, no SH0ES), A (no CMB), B (full),
  C (full, no SH0ES). Characterization gates pin: control lands
  between Planck and DESI; A relief > 8 at alpha_g in [0.03, 0.07];
  B excludes 0.105 by > 100 and prefers alpha_g in [0.008, 0.028] with
  dchi2(0) in [3, 14].

### Phase 13 audit (three most likely failure modes, cheapest tested)
1. Early-universe pipeline error — TESTED: closure gate at the Planck
   point (0.07), Aubourg cross-check (0.1%), table-vs-exact (< 2e-4),
   LCDM control between Planck and DESI.
2. h-units mismatch between distance legs — OCCURRED, caught by the
   closure check, gated permanently.
3. Inner-grid scalloping — OCCURRED, caught by profile inspection,
   fixed and documented above.

## Phase 12 — the glide referee (SN + DESI DR2 BAO)
- Data: official Cobaya-release DESI DR2 BAO files (13 measurements,
  block covariance) fetched from CobayaSampler/bao_data@master and
  byte-verified (472 / 2,547 B) in `make data`; loader pins three
  released values and the LRG1 DM-DH correlation. Retrieval 2026-07-20.
- Model split defined at the H(z) level: geometric glide
  H = H0 E_LCDM (1+z)^{-alpha_g} (so "H0 inferred at depth z" is
  H0(1+z)^{-alpha_g} exactly, and the reconciling value keeps its
  ln(73.4/67.4)/ln(1101) = 0.0122 definition); photometric drift
  alpha_p enters mu only. SN nuisances (offset, alpha_p) GLS-profiled
  with the full covariance; BAO scale s = c/(H0 rd) profiled
  analytically (enters every observable linearly). All fits are exact
  linear algebra at fixed (Omega_m, alpha_g); 89 x 131 grid.
- Efficiency: I(z; ag) = int (1+z')^{ag}/E0 dz' evaluated by weighting
  ONE Gauss-Legendre base per Omega_m with (1+z)^{ag} node powers
  (einsum over the alpha_g grid); covariance Cholesky factored once.
- Validation gates: (a) BAO-alone LCDM control must reproduce the
  published DR2 Omega_m = 0.2975 +/- 0.0086 — it does, [0.289, 0.306],
  chi2 10.3/11; (b) alpha_g = 0 SN member must equal the Phase 1 glide
  fit exactly (chi2 to 1e-6, alpha to 1e-9); (c) s-profile vs brute
  scan at 1e-6; (d) DV = (z DM^2 DH)^{1/3} identity at 1e-12.
- GATE-ASSUMPTION LESSON (recorded as an audit hit): the first draft of
  the headline gate asserted the reconciling geometric glide would be
  EXCLUDED (dchi2 > 4). Measured: dchi2 = 0.2. The gate encoded the
  expected verdict instead of characterizing the measurement; rewritten
  as characterization gates. Never gate on the hoped-for answer.
- Grid-edge NaN in the first full scan (alpha_g interval open above
  +0.06) caught by the interval routine returning nan; grid extended to
  [-0.10, +0.16] and the interval closes at +0.094.
- Prior-art scope recorded in RESULTS: running-H0/evolving-H0 fits are
  an active literature (Dainotti et al.; DESI-era evolving-H0 claims);
  the geometric/photometric split with every calibration profiled and
  the resulting "shape information is +/-0.06, significance lives in
  anchors" statement is the contribution; the absolute-scale referee
  (BAO+BBN H0 ~ 68.4) is prior art and cited as such, not re-derived.

### Phase 12 audit (three most likely failure modes, cheapest tested)
1. BAO pipeline/units error — TESTED: exact reproduction of the
   published DR2 Omega_m and chi2; DV identity at 1e-12.
2. SN pipeline drift vs Phases 1-2 — TESTED: exact reduction gate.
3. Wishful gating — OCCURRED and was caught by the data (dchi2 0.2 vs
   asserted > 4); rewritten as characterization, lesson logged.

## Phase 11 — the retrodiction theorem and the recombination squeeze
- Prior-art search FIRST (2026-07-20, snippets only, full texts still
  proxy-blocked): Zwane-Afshordi-Sorkin 1703.06265 did confront seeded
  realizations with Planck 2015 via CAMB — the CMB test as such is
  prior art. Snippets: ~0.14% of Model 1 seeds match LCDM's SN chi2
  (~0.015% better it); their CMB fits required ad hoc SUPPRESSION of
  Lambda near last scattering and still sat ~20 above LCDM's chi2. No
  statement found of the retrodiction identity, bridge structure,
  QSD-vs-Doob laws, or any closed-form census. Planck anchors fixed by
  search: 100 theta_* = 1.0411 +/- 0.0003 (2018 VI), f_EDE < 0.087
  (95%, 2018 primary spectra); z_* = 1089.9.
- Theorem R proved via the Brownian bridge (E[S(V')|S(V0)] = S(V0)V'/V0)
  BEFORE any code; the OU route (envelope e^{+dtau/2} x autocorrelation
  e^{-dtau/2} = 1) recorded as the structural reading. Scope: unkilled,
  any monotone volume clock. MC gates: bridge/martingale means to <5%
  (measured 1.1%/1.0%); exact-Gaussian identity to 1e-12.
- Conditional-law pair: exit (today) = QSD ~ D_nu1 e^{-x^2/4}; interior
  (recombination, conditioned on surviving past AND future) = Doob
  h-transform ~ D_nu1^2. Both gated by KS against killed-OU MC with the
  ORDERING as the discriminator (interior must prefer D^2, exit must
  prefer QSD).
- Census factorization licence: corr(x_rec, x_today) = (1+z_*)^{-3} =
  7.7e-10 (OU autocorrelation over dtau = 6 ln(1+z_*)); gated as an
  inequality and measured in the cosmological MC.
- SN factor: Theorem R3 bridge covariance (conditioned dx(today) = 0)
  linearized through the exact Phase 1 GLS weights -> sigma_alpha(b) =
  kappa/b exactly (kappa = 0.328 from the full Pantheon+ covariance).
  Known omissions: killing and the log nonlinearity; checked against
  the MC pass rate (6.9% linearized vs 5.3% measured at b = 1.84).
- theta_* design decisions (all model-favorable where discretionary):
  r_s granted UNPERTURBED; distance scale calibrated per realization by
  offset-only GLS on the SN range (observer's calibration); statistic
  is the SHAPE-only residual Delta ln theta_* = -[ln(D_mod/D_ref)(z_*)
  + (ln10/5) c_hat]. Null gate: constant-Lambda history -> 0 to 1e-12.
  Sign gate: energy hidden above the SN range must give POSITIVE shift
  (a first draft of this gate had the sign backwards; fixed before any
  production run — recorded as the usual argument for sign gates).
- run_lightcone extended with snapshot_lna (x recorded for ALL
  realizations at chosen steps) and history_lna_start; neither touches
  the RNG stream (gated: identical alive/x_final with and without).
  Census is three identical-RNG passes: snapshots -> glide on the
  viable window -> full history for SN passers only (memory discipline
  as in Phase 10).
- eps tolerance treated as an axis {0.02, 0.05, 0.10} rather than one
  number, since the Planck EDE bound is model-dependent; the tightest
  quoted claim uses the most generous eps.

### Phase 11 audit (three most likely failure modes, cheapest tested)
1. Conditional-law misidentification (QSD where Doob belongs) — TESTED
   (cheapest and sharpest): KS ordering gates on killed-OU MC, then the
   same comparison inside the full cosmological run.
2. theta_* pipeline sign/normalization error — TESTED: exact null gate
   (constant Lambda -> 0 at 1e-12) plus the positive-shift shape gate,
   which caught a real sign error in the test itself during development.
3. Census over-claiming from mean-field factors — handled structurally:
   the MC census (which contains the self-moat feedback credits) is
   reported alongside the closed form, and the headline number is the
   MODEL-FAVORABLE one.

### Phase 10 audit (three most likely failure modes, cheapest tested)
1. Singular start — OCCURRED and was caught by zero-survivor output;
   fixed with analytic seeding, asserted to 1e-10 against L1.
2. Moment-expansion cancellation — checked against the closed-form
   V_lc (ratio 1.0045, start-up truncation understood).
3. Feedback misread as solver error — bounded by the weak-feedback
   mu=0.25 agreement (4%) and the b_emp = b_th match at mu=0.1.
