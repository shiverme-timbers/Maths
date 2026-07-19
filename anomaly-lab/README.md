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
(Λ ~ V^(−1/2) excluded at 17σ) in Phase 7, and the exact reduction of
Everpresent Λ to an Ornstein–Uhlenbeck process (`docs/ou_reduction.md`)
in Phase 8.

Layout: `src/` analysis code (phase1–4), `tests/` regression gates,
`figures/` generated tables + plots, `data/` raw data (fetched, not
committed), `docs/` the Phase 4 design document.

Setup: `python3 -m venv .venv && .venv/bin/pip install numpy scipy
matplotlib pandas pytest`.
