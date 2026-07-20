# anomaly-lab

Cosmology anomaly research pipeline. Start with **RESULTS.md** (findings,
plain language, graded publication/demonstration); **LOG.md** records every
methodological decision and per-phase audits.

```
make data      # download + byte-verify Pantheon+SH0ES catalog & covariance
make test      # pytest gates for every phase (Phase 1 is a hard regression gate)
make figures   # regenerate every number and figure in RESULTS.md
```

Highlights: the volume-exponent measurement p = −0.009 ± 0.039
(Λ ~ V^(−1/2) excluded at 17σ) in Phase 7; the exact reduction of
Everpresent Λ to an Ornstein–Uhlenbeck process (`docs/ou_reduction.md`)
in Phase 8; the Weber-function mortality law (`docs/weber_backbone.md`)
in Phase 9; the closed-form solution of light-cone Model 1
(`docs/lightcone_model1.md`) in Phase 10; and the retrodiction theorem
(conditioned on today, the model's mean history IS ΛCDM) plus the
recombination squeeze (best case ~10⁻⁶ before the acoustic-scale test)
in Phase 11 (`docs/recombination_squeeze.md`); and the glide referee —
DESI DR2 BAO + Pantheon+ measuring the geometric Hubble-tension glide
to α_g = +0.036 ± 0.06 (shape alone cannot attribute the tension;
running-H0 significances live in their anchors) in Phase 12; and the
full anchor ladder in Phase 13 — without the CMB a late-time glide
fully carries the Hubble tension (α_g = 0.050, Δχ² = 14), with the CMB
the escape closes (residual 3.8σ; the reconciling value dead at 14σ),
while the complete ladder prefers a small positive glide
α_g = +0.018 ± 0.006 (Δχ² = 7.5) — DESI's dynamical-dark-energy signal
compressed into one number, and provably not the same thing as the
Hubble tension. Phase 14 audits who owns that preference: no single
BAO tracer (Lyα actually opposes it), most of it is the local anchor
leaking in (tension-free core: 1.9σ), and the supernovae contribute
exactly nothing once photometric standardization drift is allowed —
their role in dynamical-dark-energy evidence is conditional on
assuming no drift. Phase 15 rebuilds the ladder on the true w0–wa
background — validated dead-on against the published DESI DR2+CMB+
Pantheon+ point (−0.84, −0.60) — and refines the finding: drift freedom
cuts SN information 13× (not to zero), moves the dark-energy verdict by
only ~1 χ² unit (tension-free core 1.5–1.9σ), and reveals a chimera —
with the local anchor included the best fit flips from thawing to
phantom (w0 = −1.08, wa = 0): the tension and the dark-energy hint
deform w(z) in opposite directions.

Layout: `src/` analysis code, `tests/` regression gates,
`figures/` generated tables + plots, `data/` raw data (fetched, not
committed), `docs/` theory notes and design documents.

Setup: `python3 -m venv .venv && .venv/bin/pip install numpy scipy
matplotlib pandas pytest`.
