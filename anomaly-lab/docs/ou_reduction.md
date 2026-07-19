# The hidden clock: Everpresent Λ is an Ornstein–Uhlenbeck process in log-4-volume time

Status: proved (physics rigor), with all three consequences verified
numerically in `src/phase8.py` / `tests/test_phase8.py`. The mathematical
ingredients are classical — Itô's lemma, the Lamperti-type scaling
transform, OU spectral theory, Sheppard's orthant formula (1899), Yaglom
limits. The *identification* — that the minimal Everpresent-Λ cosmology
reduces exactly to this structure, and what follows for cosmic mortality
and the conditional vacuum-energy distribution — appears to be new. A
targeted prior-art search (`docs/prior_art.md`, 2026-07-19) confirms the
literature contains the marginal law (Λ ~ ±1/√V) and the qualitative
"sign flips once per Hubble time" folklore, and names the H² < 0 crash
phenomenon, but no OU/stationary-process identification, no analytic
survival law, no conditional (Rayleigh) distribution, and no exact
flip formula were found. Full-text access was proxy-blocked, so the
search rests on abstracts and snippets; the novelty claim is offered
with that caveat, and the original ADGS Model 1 update rule (confirmed
verbatim by search) is identically our dS = ξ√dV, ρ_Λ = μS/V — so the
reduction applies to the literature's Model 1 directly, up to their use
of the past light cone volume for V (the reduction is insensitive to
which monotone V drives the noise).

## 1. The reduction (exact, no approximation)

The model: dS = ξ√(dV), ξ ~ N(0,1) — i.e. **S is a standard Brownian
motion in the 4-volume V** — and ρ_Λ = μ S/V.

Define the dimensionless vacuum variable and the log-volume clock

    x ≔ S / √V ,        τ ≔ ln V .

Itô's lemma on x(V) = S V^(−1/2):

    dx = V^(−1/2) dS − ½ S V^(−3/2) dV
       = dW_τ − ½ x dτ ,

since dS = dW_V has variance dV = V dτ, so V^(−1/2) dW_V is a standard
Brownian increment in τ. Therefore

> **Lemma (OU reduction).** x(τ) is an Ornstein–Uhlenbeck process,
> dx = −½ x dτ + dW_τ, with relaxation rate θ = ½ and stationary law
> N(0, 1). Exactly: ρ_Λ = μ x V^(−1/2), with x stationary-OU in ln V.

Three remarks. (i) This is *autonomous*: the cosmology (how V relates to
cosmic time, matter content, backreaction) never enters the law of x —
it only decides how fast the τ-clock ticks and where absorbing
boundaries sit. All stochastic structure of the model lives in one
universal process. (ii) The model's celebrated "tracking" (|ρ_Λ| ~
1/√V) is the statement that x is *stationary with unit variance* — no
tuning, by construction. (iii) Our integrator's seeding S₀ ~ N(0, √V₀)
is precisely the OU stationary law: the simulation was exactly
stationary from step one (a fact we chose for regularization in Phase 3
and can now justify structurally).

## 2. Theorem A — the sign-flip law (Sheppard, 1899, meets cosmology)

The stationary OU autocorrelation is E[x(τ)x(τ+Δ)] = e^(−Δ/2). For a
bivariate Gaussian pair with correlation ρ, the probability the two
values have opposite signs is arccos(ρ)/π (Sheppard's orthant formula).
Hence the expected number of grid-detected sign changes of ρ_Λ across a
simulation with τ-steps Δτ_i is exactly

    E[N_flips] = Σ_i arccos( e^(−Δτ_i / 2) ) / π .

For small steps this is ≈ Σ (Δτ_i)^(1/2)/π√2·... ∝ Δτ^(−1/2) per unit τ:
the crossing count *diverges* with resolution (OU paths are
Brownian-rough), which converts Phase 3's honesty caveat ("flip counts
are resolution-dependent") into a proved property with an exact constant.

**Verification with zero free parameters:** the Phase 3 production run
(μ = 0.01, Δln a = 0.002, so Δτ_i = Δln V_i along the matter-era
trajectory) predicts **104.2** flips per realization; the run measured
**103.4 ± 0.95** (1000 realizations). Phase 8 further checks the full
arccos law at three grid resolutions — not merely the √Δ scaling, but
the absolute counts.

## 3. Theorem B — the cosmic mortality law

In the Λ-dominated regime, H² = ρ_Λ (matter negligible), so the universe
survives iff x > 0: **crunch = absorption of the OU process at the
origin**. The OU generator L = ½∂² − ½x∂ has Hermite eigenfunctions
H_n with eigenvalues −n·θ = −n/2; Dirichlet data at 0 retain the odd
ones, so the slowest surviving mode is H₁(x) = x with rate θ = ½.
Therefore the survival probability decays as

> **P(no crunch by 4-volume V) ∝ e^(−τ/2) = V^(−1/2).**

The universe's mortality is governed by the *same square root of the
4-volume as its vacuum noise* — the model's signature exponent prices
its own extinction. During matter domination the absorbing boundary
sits at x = −b(τ) with b = (Ω_m/μ)a^(−3)√V ∝ a^(−3/4) → 0, so the
hazard turns on gradually and approaches the asymptotic rate ½ from
below; the V^(−1/2) law is exact in the late-time limit. Phase 8
extends the integrator into the future (a > 1) and fits the tail slope
of ln P(survival) against τ.

Corollary (no eternal minimal Everpresent-Λ universes): since the
boundary b(τ) → 0 and OU is recurrent, **every realization crunches
almost surely**. The Phase 3 "survivors" are transients; conditioning on
survival-to-today was not a technicality but the entire content of the
model's success.

## 4. Theorem C — the vacuum energy of surviving universes is Rayleigh

Conditioned on survival (the Yaglom quasi-stationary limit of OU killed
at 0), the distribution of x converges to the normalized product of the
lowest Dirichlet eigenfunction and the stationary density:

    p(x | alive) → x e^(−x²/2) ,   x > 0     — the Rayleigh(1) law,

with mean √(π/2) ≈ 1.2533. Hence in the late-time limit,

> **ρ_Λ | survival  =  μ V^(−1/2) · R ,   R ~ Rayleigh(1).**

A closed-form, parameter-free prediction for the conditional vacuum
energy — the sharpened version of the model's "Ω_Λ is naturally O(1)"
folklore: not merely O(1), but Rayleigh, with the low-ρ_Λ tail vanishing
linearly (dying universes are culled) and the high tail Gaussian.
Phase 8 verifies by evolving deep into Λ domination and comparing the
surviving x-population against Rayleigh(1) (KS statistic).

## 5. What this buys, conceptually

- Every Phase 3/6/7 numerical observation about the stochastic model now
  has an analytic home: the tracking (stationarity), the flip counts
  (Theorem A), the crunch epidemic and survival conditioning (Theorem B),
  the O(1) conditional Ω_Λ (Theorem C), and the w_eff drift (the
  deterministic envelope, Phase 7's p = ½ member, is the decay of the
  V^(−1/2) prefactor with x frozen at its conditional mean).
- The falsification chain sharpens into one sentence: *Pantheon+ measures
  the envelope exponent p = −0.009 ± 0.039, and the OU reduction proves
  the stochastic dressing cannot rescue p = ½, because its every feature
  (jitter, drift, mortality) is a rigid consequence of one
  parameter-free process.*
- Method note in the spirit of the request: nothing here required new
  data or new mathematics — only noticing that dS = ξ√dV *is* the
  defining property of Brownian motion in V, at which point a
  126-year-old orthant formula retro-dicts a number our simulation had
  already produced.
