# anomaly-lab

Cosmology anomaly research pipeline. Start with **RESULTS.md** (findings,
plain language, graded publication/demonstration); **LOG.md** records every
methodological decision and per-phase audits.

```
make data      # download + byte-verify Pantheon+SH0ES catalog & covariance
make test      # 22 pytest gates (Phase 1 is a hard regression gate)
make figures   # regenerate every number and figure in RESULTS.md
```

Layout: `src/` analysis code (phase1–4), `tests/` regression gates,
`figures/` generated tables + plots, `data/` raw data (fetched, not
committed), `docs/` the Phase 4 design document.

Setup: `python3 -m venv .venv && .venv/bin/pip install numpy scipy
matplotlib pandas pytest`.
