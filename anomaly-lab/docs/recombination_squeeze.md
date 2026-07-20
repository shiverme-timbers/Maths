# The retrodiction theorem and the recombination squeeze

Companion to `docs/ou_reduction.md`, `docs/weber_backbone.md`,
`docs/lightcone_model1.md`. Code: `src/phase11.py`; gates:
`tests/test_phase11.py`; figure: `figures/recombination_squeeze.png`;
census table: `figures/recombination_squeeze.csv`.

## 1. Theorem R — Everpresent Λ retrodicts ΛCDM and forecasts 1/V

**Setting.** Any Everpresent-Λ model of the ADGS Model 1 family:
dS = ξ√dV (S a standard Brownian motion in the 4-volume V, S(0) = 0),
ρ_Λ = μ S/V. Any monotone volume clock (comoving or light-cone), any
cosmology, no crunch-conditioning.

**R1 (backward — the retrodicted constant).** For every V′ < V₀,

    E[ρ_Λ(V′) | ρ_Λ(V₀)] = ρ_Λ(V₀).

*Proof.* Conditioned on its endpoint, a Brownian path from S(0) = 0 is
a Brownian bridge, so E[S(V′) | S(V₀)] = S(V₀)·V′/V₀; multiply by μ/V′.
∎

Conditioned on the vacuum's value **today**, the model's mean history is
a **cosmological constant — at every past epoch simultaneously**. The
mechanism is a structural cancellation: the bridge interpolates linearly
in V while ρ_Λ divides by V. In the OU language of Phase 8 the same
cancellation reads e^{+Δτ/2} (envelope growth into the past) ×
e^{−Δτ/2} (autocorrelation decay) = 1: the relaxation rate ½ and the
envelope exponent ½ are the *same* ½, and they annihilate in the
conditional mean.

**R2 (forward — the 1/V forecast).** For every V′ > V₀,

    E[ρ_Λ(V′) | ρ_Λ(V₀)] = ρ_Λ(V₀) · V₀/V′,

by the martingale property of S. The *expected* future vacuum decays as
1/V — faster than its own 1/√V envelope (regression to the mean). A
falsifiable structural distinction from ΛCDM: the model's mean forecast
is w_eff = −1 + (1/3)·d ln V/d ln a ≈ +1 (stiff-fluid-like fading), its
mean retrodiction w = −1 exactly.

**R3 (the bridge noise).** Var[ρ_Λ(V′) | ρ_Λ(V₀)] = μ²(1/V′ − 1/V₀),
i.e. std = √(1 − V′/V₀) × the tracking envelope μ/√V′. In boundary
units (Phase 10): the deviation from the retrodicted constant at past
epoch τ′ = τ₀ − Δ is Gaussian with std ρ_m(τ′)·√(1 − e^{−Δ})/b — an
"everpresent noise floor" of fractional-matter-density size 1/b that
switches on over Δτ ≈ 1 (one-sixth of an e-fold of scale factor in the
light-cone clock).

**Why this matters.** (i) It explains *mechanically* why a few percent
of realizations mimic ΛCDM over the SN range (Phase 10's 5.3%): passers
are paths hugging their own conditional mean, and the pass rate is the
Gaussian mass of a tube around the bridge mean (§3). (ii) It converts
"Everpresent Λ is hard to distinguish from ΛCDM at late times" from a
numerical accident into a theorem — with the exact sense in which it
*fails*: the conditional mean is ΛCDM, the conditional **variance** is
everpresent. Everything that kills the model below kills it by
variance, not by mean.

## 2. The two conditional laws: one Weber function, squared or not

Phase 9 established that the killed-OU generator's principal
eigenfunction is ψ₁(x) = e^{x²/4} D_{ν₁}(x) with D_{ν₁}(−b) = 0,
λ(b) = ν₁/2, and the stationary weight is m(x) = e^{−x²/2}. Two
distinct conditional laws follow for a population observed alive:

- **exit law** (observed *now*, no future conditioning — "today"):
  the Yaglom/QSD density q(x) ∝ ψ₁ m = D_{ν₁}(x) e^{−x²/4};
- **interior law** (observed at an epoch with ≫1 relaxation time of
  surviving history on *both* sides — "recombination"): the Doob
  h-transform tilts the QSD by the future-survival factor h ∝ ψ₁,

      p_int(x) ∝ ψ₁² m = **D_{ν₁}(x)²**.

Limits (sanity): b → ∞ gives ν₁ → 0, both laws → N(0,1); b = 0 gives
ν₁ = 1, exit law → Rayleigh (Phase 8, Theorem C), interior law →
x² e^{−x²/2} (the taboo-process/Bessel-like tilt). The distinction is
textbook QSD theory; the point here is that it is *cosmology*: the same
population follows D e^{−x²/4} at exit and D² in the interior, verified
by KS-ordering gates on killed-OU Monte Carlo (interior: KS 0.009 vs
D², 0.055 vs QSD; exit: 0.006 vs QSD, 0.067 vs D²). In the full
cosmological integrator the D² law holds where the census needs it —
the near-zero region, P(|x| < εb) predicted to 1–3% — while the
*global* shape is distorted toward QSD-like near the boundary by the
self-moat feedback (survivors observed *below* the mean-field boundary,
impossible in mean field); the clean ordering claim is scoped to the
constant-boundary control accordingly.

## 3. The recombination squeeze (light-cone Model 1)

Light-cone Model 1 has one parameter: μ, equivalently the constant
boundary b = 0.18398/μ (Phase 10, L3). Four requirements for a
realization to be *our* universe, and their closed forms:

| requirement | probability | closed form |
|---|---|---|
| alive today | S(b) | exp(−6λ(b) ln(1/a_start)), λ from D_{ν₁}(−b)=0 |
| Λ-like today (Ω_Λ ∈ [0.60, 0.75]) | P_win(b) | QSD mass of x ∈ [1.5b, 3b] |
| SN-smooth (Phase 1 glide pass) | P_SN(b) | bridge-Gaussian tube, σ_α = κ/b (κ from the exact Pantheon+ GLS weights; Theorem R3 linearized) |
| CMB-quiet at recombination (\|ρ_Λ\| ≤ ε ρ_m at z_*) | P_CMB(b, ε) | Doob mass of \|x\| < εb |

**Factorization licence.** corr(x(τ_rec), x(τ_today)) = e^{−Δτ/2} =
(1+z_*)^{−3} ≈ 8×10⁻¹⁰: the recombination-epoch vacuum is *provably
independent* of everything the late-time factors condition on, so the
product is exact up to the (verified) QSD/Doob approximations.

**Physics of the fourth factor.** Exact tracking (L2) — the model's
raison d'être, the property that solves the coincidence problem — holds
at *every* epoch, so the vacuum fluctuates with std ρ_m(z_*)/b at
recombination. Planck 2018 measures 100θ_* = 1.0411 ± 0.0003 (0.03%)
and bounds any smooth early-dark-energy-like component near last
scattering at the few-percent level (f_EDE < 0.087 at 95% CL from the
primary spectra; generic tracking components are constrained more
tightly still). By Theorem R1 the conditional *mean* at z_* is today's
Λ — a harmless ~10⁻⁹ of ρ_m there. The conditional *variance* is the
full stationary size. **Everpresence dies by its variance.** The
literature saw this numerically: Zwane–Afshordi–Sorkin could only fit
the CMB after ad hoc *suppression* of Λ near last scattering, and even
then at Δχ² ≈ +20 relative to ΛCDM. The squeeze quantifies, in closed
form, exactly how much luck "no suppression" costs.

**The squeeze itself.** S(b) rises with b (deeper moat), P_CMB(b, ε)
rises with b (tolerance εb widens), but P_win(b) collapses as
e^{−(1.5b)²/2} (today's Ω_Λ needs a 1.5b–3b excursion) and P_SN falls
as b shrinks (bridge noise 1/b widens the glide scatter). The product
has an interior maximum in b — the model's global best case:

> P_max = 4.2×10⁻⁷ / 1.1×10⁻⁶ / 2.1×10⁻⁶ at ε = 0.02 / 0.05 / 0.10,
> in every case at b* = 2.0, i.e. **μ* = 0.092** — essentially the
> μ ≈ 0.1 the literature simulates. Monte Carlo census at μ = 0.10
> (400k realizations, all feedback credits): SN+CMB joint counts
> 7 / 24 / 43 per 400k; adding the acoustic-scale shape test at a
> TEN-sigma tolerance: **0 / 0 / 2 per 400k** (0 everywhere at
> Planck's actual 1σ). Median acoustic shift of SN passers:
> |Δln θ_*| = 0.0655 = 227 σ_Planck.

**The fifth kill (kept out of the closed form, conservatively).** For
the realizations that pass all four cuts, the acoustic-scale *shape*
test remains: with r_s granted unperturbed (model-favorable) and the
distance scale calibrated on the SN range exactly as an observer would,
the bridge jitter accumulated over 2.3 < z < z_* still shifts
θ_* = r_s/D_M(z_*). Planck's fractional precision is 2.9×10⁻⁴; the
measured shifts among SN-passing survivors are ~10–100× that (see
RESULTS.md), multiplying a further ~10⁻¹–10⁻² even at a 10σ tolerance.

## 4. Prior art and scope

- The CMB confrontation *as such* is prior art:
  [Zwane, Afshordi & Sorkin (2018)](https://arxiv.org/abs/1703.06265)
  ran seeded realizations through CAMB against Planck 2015, and
  [Aspects II](https://arxiv.org/abs/2307.13743) revisits SN fits.
  Search snippets (2026-07-20; full texts proxy-blocked, standing
  caveat) report: ~0.14% of Model 1 seeds match ΛCDM's SN χ², ~0.015%
  better it; CMB fits required suppressing Λ near last scattering and
  remained Δχ² ≈ +20 above ΛCDM. Nothing found stating the retrodiction
  theorem, the bridge structure, the QSD/Doob recombination laws, or
  any closed-form/parameter-free census; those appear to be new, with
  the same access caveat as `docs/prior_art.md`.
- The squeeze is scoped to the *minimal, unsuppressed* light-cone
  Model 1 with Ω_m = 0.334 fixed, matter era only (radiation omitted;
  in the radiation era the same tracking property holds with a
  different constant, so the squeeze can only tighten), ε treated as a
  free tolerance spanning generous-to-tight (0.02–0.10), r_s granted
  unperturbed, and mean-field closed forms cross-checked against the
  feedback-bearing simulation (feedback *helps* the model — the
  self-moat suppresses mortality and enhances the viable tail ~15× at
  μ = 0.1 — and the MC census below includes that credit).
- Theorem R is elementary probability (Brownian bridge + martingale);
  its content is the *identification* — that the ADGS noise law makes
  "conditioned on today, the mean history is ΛCDM" an exact statement,
  and that the ½-vs-½ cancellation behind it is the same square root
  that runs the whole program (envelope, mortality, flip law).

## 5. Verdict

The model class is squeezed between two of its own virtues: tracking
(everpresence) guarantees O(1) vacuum noise at recombination, and
stationarity guarantees today's Ω_Λ is typical-sized — so demanding
*both* "quiet at z_*" *and* "Λ-like today" costs the product of two
small, anti-correlated-in-b probabilities, times mortality, times SN
smoothness. Its best case over the entire parameter space is a ~10⁻⁶
coincidence before the acoustic-scale shape test, and the model was
invented to *avoid* a coincidence. The measured late-time envelope
(Phase 7: p = −0.009 ± 0.039, Λ ~ V^{−1/2} excluded at 17σ) and the
recombination squeeze close the arc from both ends.
