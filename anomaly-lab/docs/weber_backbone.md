# The Weber backbone: one special function under both hemispheres

Companion to `docs/ou_reduction.md`. Code: `src/phase9.py`; gates:
`tests/test_phase9.py`; figure: `figures/weber_backbone.png`.

## 1. The observation

This lab has two hemispheres that never touched:

- the **quantum** one (Phases 4–6): Dirac level crossings, where the
  two-level amplitude equations of the Landau–Zener sweep are solved —
  exactly, since Zener (1932) — by **parabolic cylinder (Weber)
  functions** D_ν(z) at *complex* index ν = −1 − iΔ²/(2v); the transfer
  exponent e^(−πΔ²/v) is the Stokes phenomenon of D_ν;
- the **stochastic** one (Phase 8): the Everpresent-Λ vacuum as an OU
  process, whose crunch statistics are governed by the killed generator's
  spectrum.

These are the *same equation*. Substituting ψ = e^(x²/4)·φ into the
killed-OU eigenproblem ½ψ″ − ½xψ′ = −λψ turns it into the Weber equation

    φ″ + (2λ + ½ − x²/4) φ = 0 ,

whose decaying solution is D_{2λ}(x). An absorbing boundary at x = −b
imposes D_{2λ}(−b) = 0, so the mortality exponent of the universe is
**exactly the smallest index-zero of a parabolic cylinder function**:

    λ(b) = ν₁(b)/2 ,   D_{ν₁}(−b) = 0 .

The Dirac sea's transfer rate and the vacuum's death rate are two
boundary behaviors — one in the Stokes/complex-index plane, one on the
real-index zero locus — of the single function D_ν. That is the
connection that was "subtly in the mathematics already": both hemispheres
of the program had been computing asymptotics of the same object.

## 2. Exact consequences (all verified in code)

- **λ(0) = ½** exactly: D_ν(0) = 2^(ν/2)√π / Γ((1−ν)/2) vanishes first
  at ν = 1 — Phase 8's mortality exponent recovered from the zeros of a
  Gamma function. (Verified to 10⁻¹²; the higher modes ν = 3, 5, …
  reproduce the full odd-Hermite spectrum.)
- **λ(b) = ½ − b/√(2π) + O(b²)**: the linear mortality correction for a
  shallow boundary; the coefficient is the stationary Gaussian density
  at the origin (first-order perturbation theory). Verified numerically
  to 5 digits (0.398933 vs 1/√(2π) = 0.398942).
- λ(b) decays to zero super-exponentially for deep boundaries
  (Kramers-type escape) — computed via `scipy.special.pbdv` root-finding,
  no asymptotic formula trusted where the exact zero is computable.

## 3. The zero-parameter actuarial table

With b(τ) = (Ω_m/μ)a⁻³√V extracted from the simulation (mean over the
living population), the *entire survival curve* of 400,000 simulated
universes is predicted with no fitted parameters, three classical
ingredients deep:

1. the OU reduction (Itô);
2. the killed Fokker–Planck equation, solved by Crank–Nicolson with the
   moving boundary (or its adiabatic approximation, the Weber hazard
   λ(b(τ)));
3. the **Broadie–Glasserman–Kou continuity correction**: the simulation
   monitors the crunch condition once per grid step, and a discretely
   monitored barrier absorbs less than a continuous one by an exactly
   known barrier shift β√Δτ, β = −ζ(½)/√(2π) ≈ 0.5826 — mathematics
   imported unchanged from barrier-option pricing. The universe's
   survival is priced like a knock-out option on an OU underlying.

Results (μ = 0.3, 400k universes, τ spanning ~30 units, survival falling
through 3.5 decades): measured tail slope −0.4776 vs FP prediction
−0.4813 (adiabatic −0.4927; asymptote −½). Full-curve agreement within
RMS 0.40 in log-survival, with the residual *attributed by decomposition*:

- pure OU paths killed on the same discrete schedule match the FP+BGK
  solution to RMS 0.14 (the machinery is sound);
- the same OU paths differ from the cosmological simulation by RMS 0.54:
  the **mean-field single-b(τ) approximation** is the dominant residual.
  Mechanistically: a near-crunch universe (ρ_Λ < 0) expands slower,
  accumulates *more* 4-volume per e-fold, and thereby deepens its own
  absorbing boundary b ∝ √V — a stabilizing self-interaction between a
  universe's vacuum and its own mortality that the one-boundary
  approximation cannot see. The exact tail theorems are untouched by
  this (b → 0 late regardless); an exact treatment would evolve the
  joint (x, V) Fokker–Planck in 2D — left open, cleanly posed.

## 4. Caveats

Mean-field b(τ) as above (quantified, dominant, mechanism identified);
BGK correction is itself asymptotic in √Δτ (subdominant, 0.14); the
identification of the LZ and OU problems is at the level of the shared
differential equation and its special function — no claim of a physical
duality beyond that shared backbone is made.
