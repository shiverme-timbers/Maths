# Prior-art search for the OU reduction (Phase 8) — 2026-07-19

Method: web search only. The container's proxy blocks all full-text
retrieval (arXiv abs/pdf/html, ar5iv, IOPscience, ResearchGate,
Perimeter, Internet Archive, Semantic Scholar API all return 403), so
this audit rests on search-result snippets and abstracts surfaced by
queries targeted at each specific claim. That is a real limitation: a
result buried in a paper without matching search terms would be missed.
Claims below are scoped accordingly.

## The model's literature (found, confirming our implementation)

- Ahmed, Dodelson, Greene & Sorkin, "Everpresent Lambda"
  [astro-ph/0209274](https://arxiv.org/abs/astro-ph/0209274)
  (Phys. Rev. D 69, 103523 (2004)) — the original model. Search
  snippets confirm Model 1's update rule
  Λ_t = (Λ_{t−dt} V_{t−dt} + 8πα ξ_t √(V_t − V_{t−dt})) / V_t —
  **identically our dS = ξ√dV, ρ_Λ = μS/V** (their α ↔ our μ), with one
  scoping difference: their V is the past light cone 4-volume, ours the
  comoving-normalized 4-volume ∫a³dt. The OU reduction is insensitive
  to this choice (it holds in τ = ln V for whichever V drives the
  noise); the numerical τ(ln a) mapping differs.
- Ahmed & Sorkin, "Everpresent Λ II: Structural Stability"
  [arXiv:1210.2589](https://arxiv.org/abs/1210.2589) (PRD 87, 063515) —
  robustness of the phenomenology to ad hoc choices.
- Zwane, Afshordi & Sorkin, "Cosmological Tests of Everpresent Λ"
  [arXiv:1703.06265](https://arxiv.org/abs/1703.06265) — confronts
  variant models with SN/CMB data.
- Das, Nasiri & Yazdi, "Aspects of Everpresent Λ (I)"
  [arXiv:2304.03819](https://arxiv.org/abs/2304.03819) (JCAP 10 (2023)
  047) and "Aspects of Everpresent Λ (II)"
  [arXiv:2307.13743](https://arxiv.org/abs/2307.13743) (JCAP 10 (2024)
  076) — the current statistical studies. Aspects II names the
  **"H² < 0 crash"** phenomenon — our "crunch" — and handles it as a
  numerical difficulty; snippets report that *a small fraction of Model
  1 seeds fit SN Ia better than ΛCDM* (their models and statistics
  differ from our minimal implementation — see reconciliation note
  below).
- Related formal work: "Fluctuations and Correlations in Causal Set
  Theory" [arXiv:2407.03395](https://arxiv.org/abs/2407.03395)
  (CQG 2025) — microscopic action-fluctuation correlations, not the
  cosmological process-level statistics.

## What IS prior art for our statements

1. The marginal law "Λ statistically close to ±1/√V at each epoch" —
   the model's defining folklore, everywhere in the above. Our
   "stationarity of x" restates this *marginal* fact.
2. The qualitative statement that "the sign of Λ changes roughly once
   per Hubble time" — found verbatim in search snippets of the
   literature. Our Theorem A is the exact, resolution-explicit version
   (and shows the naive count is divergent; the well-defined object is
   the two-epoch sign-change probability arccos(e^(−Δτ/2))/π).
3. Crashes/crunches as a phenomenon, and SN Ia confrontation of
   realizations — both present in Aspects II (numerically).

## What we could NOT find (the apparent novelty)

Targeted searches combining the literature with each item returned
nothing in the Everpresent-Λ context:

- the **process-level identification**: x = S/√V is an
  Ornstein–Uhlenbeck process (θ = ½) in the log-4-volume clock
  τ = ln V, with autocorrelation e^(−Δτ/2) — i.e. the temporal
  *structure*, beyond the marginal 1/√V magnitude;
- the **exact sign-flip law** (Sheppard/arccos) and its resolution
  divergence;
- the **mortality law** P(survival) ∝ V^(−1/2) from the killed-OU
  spectral gap, and the corollary that every realization crunches
  almost surely;
- the **Rayleigh (Yaglom) law** for Λ conditioned on survival.

The OU survival/quasi-stationary mathematics itself is textbook and
actively studied (e.g. analytic OU survival analysis, J. Stat. Phys.
2020/2024) — the novelty claim is strictly the *identification and its
cosmological consequences*, never the stochastic machinery.

## Phase 11 addendum (2026-07-20): the CMB confrontation

Targeted snippet-level searches (full texts still proxy-blocked):

- [Zwane, Afshordi & Sorkin](https://arxiv.org/abs/1703.06265) DID run
  seeded realizations through CAMB against Planck 2015 — the CMB
  confrontation as such is prior art. Snippets recovered: ~0.14% of
  Model 1 seeds produce SN Ia chi2 comparable to ΛCDM (~0.015% better);
  their CMB fits required **suppressing Λ near the last scattering
  surface**, and even so remained Δχ² ≈ +20 above ΛCDM. This is the
  literature's own numerical sighting of the recombination problem that
  Phase 11 closes in closed form for the unsuppressed minimal model.
- Planck anchors (2018 VI, via search): 100 θ_* = 1.0411 ± 0.0003;
  f_EDE < 0.087 (95% CL, primary spectra).
- NOT found in any search: the retrodiction identity
  E[ρ_Λ(past)|ρ_Λ(today)] = ρ_Λ(today) (Brownian-bridge cancellation),
  the 1/V conditional forecast, the exit-vs-interior (QSD vs Doob D²)
  law pair for surviving realizations, or a closed-form/parameter-free
  census with a global best case over the model's parameter. Claimed as
  new with the standing access caveat.

## Reconciliation note (flagged for follow-up, affects Phase 6c scope)

Aspects II reportedly finds some Model 1 realizations fitting SN Ia
*better* than ΛCDM, while our Phase 6c finds 0/96 Ω_Λ-conditioned
realizations of the minimal model consistent with the measured glide.
These are not directly contradictory — different model variants
(light-cone vs comoving volume, their fluctuation recipes), different
statistics (their full likelihood with per-realization parameter
freedom vs our fixed-Ω_m glide compression), different conditioning —
but the tension must be stated rather than hidden: our falsification
claims are scoped to the minimal ρ_Λ = μS/V implementation with
Ω_m = 0.334 fixed, and a faithful re-implementation of the literature's
Model 1 (light-cone volume, their parameter freedoms) is the right next
step before asserting any conflict with their conclusions.
