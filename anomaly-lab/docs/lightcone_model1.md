# Closed-form theory of light-cone Model 1, and the Aspects II reconciliation

Companion to `docs/ou_reduction.md` and `docs/weber_backbone.md`.
Code: `src/phase10.py`; gates: `tests/test_phase10.py`; figure:
`figures/lightcone_model1.png`. Model: the original ADGS Model 1
([astro-ph/0209274](https://arxiv.org/abs/astro-ph/0209274)) with the
noise driven by the past light cone 4-volume, as in the literature —
the variant our Phases 3–8 replaced with the comoving 4-volume.

## 1. Three exact matter-era lemmas

With a = C t^(2/3), η = 3t^(1/3)/C, χ(t′,t) = η(t) − η(t′):

**L1 (volume law).** V_lc(t) = (4π/3)∫₀ᵗ a³χ³ dt′ = (4π/3)·27·t⁴·I with
the cone-shape integral

    I = ∫₀¹ u²(1 − u^(1/3))³ du = 1/3 − 9/10 + 9/11 − 1/4 = **1/660**

so **V_lc = (3π/55) t⁴**. (Verified: simulation/formula ratio 1.0045,
the small excess being start-up truncation; the shape integral is
test-gated to 10⁻⁵.)

**L2 (exact tracking / true everpresence).** d ln V_lc/d ln a = 6
(measured: 5.9999), and V_lc^(−1/2) ∝ t⁻² ∝ ρ_m: the fluctuation scale
of Λ tracks the matter density *exactly*, at every epoch — not the
a^(3/4) catch-up of the comoving variant. This is the precise sense in
which the literature's Λ is "everpresent", and it is also why the
deterministic envelope behaves like dark matter (w_eff = 0) during
matter domination: same decay law, so the *dark-energy-like* behavior
today must come entirely from the fluctuation x being currently
positive, not from the envelope.

**L3 (constant absorbing boundary).** In the OU reduction (exact for
any volume clock), the crunch boundary is

    b = (Ω_m/μ) a⁻³ √V_lc = (4/9)·√(3π/55)/μ = **0.18398/μ**,  constant.

(Measured: 1.820 vs 1.840 at μ = 0.1.) Constant boundary ⇒ constant
Weber hazard ⇒ **survival = exp[−6λ(b)·ln(a/a_start)]** with λ(b) from
the parabolic-cylinder zeros of Phase 9, and the conditional vacuum
energy in closed form: **Ω_Λ = x/(x + b)** with x drawn from the
b-boundary quasi-stationary density p(x) ∝ D_{ν₁(b)}(x)·e^(−x²/4).

## 2. What the simulation confirms, and what backreaction adds

- Mortality is exponential in ln a with the predicted structure; at
  μ = 0.25 the measured rate matches −6λ(b) to 4% (−1.501 vs −1.447).
- At μ = 0.10 the measured rate is ~0.55× mean-field (−0.186 vs
  −0.343): the **self-moat feedback** (Phase 9's mechanism, persistent
  here because b never recedes) — a near-crunch universe has smaller H,
  gains *more* 4-volume per e-fold, and so deepens its own boundary
  b ∝ √V. Mean-field is an upper bound on mortality at low μ.
- The survivor x-distribution matches the QSD in the bulk (KS 0.044 at
  n = 43k), but the *viability window* Ω_Λ ∈ [0.6, 0.75] lives in the
  tail, where the same feedback enhances the population ~15× over the
  QSD estimate (measured 6.0% of survivors vs 0.4% predicted): the
  interesting universes of this model are backreaction-selected.

## 3. The reconciliation (Phase 6c vs Aspects II)

Pushing the viable universes (μ = 0.1: 21.7% survive × 6.0% in-window
= 1.3% of all realizations) through the Phase 1 glide fitter:

    alpha_pred median −0.137, 16–84% [−0.374, +0.067],
    **pass rate 5.3%** (n = 2614)

versus **0/96** for the comoving-volume variant (Phase 6c). Both
results stand, and the apparent tension with
[Aspects II](https://arxiv.org/abs/2307.13743)'s report that "a small
fraction of seeds fit SN Ia better than ΛCDM" dissolves
quantitatively: the light-cone model's exact tracking leaves its
survivors' recent ρ_Λ(z) history much closer to a constant than the
comoving variant's drifting envelope, so a few-percent fraction of its
viable universes are SN-consistent — a small fraction, exactly as they
say, and now with a mechanism: those are the realizations whose x
happened to hold steady over the last ~1.4 e-folds. The model remains
~95% excluded per viable universe, and the viable universes are
themselves ~1% of realizations; but "occasionally fits SN" is correct
for the light-cone variant and incorrect for the comoving one. Scoping
of our Phase 6c falsification updated accordingly.

## 4. Caveats

Radiation era omitted (integration starts at matter-radiation
equality-ish, a = 2.9×10⁻⁴; the literature's runs include it and its
different tracking constant); the exact ADGS normalization of α vs our
μ not calibrated (structure, not normalization, is compared);
mean-field statements labeled as such with the feedback direction
identified; Ω_m = 0.334 fixed throughout.
