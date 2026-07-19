# Design: Dirac spectral flow on an FRW background with a Λ-sweep (dS → AdS → dS)

Status: design document + working 1+1 prototype (`src/phase4_curved_ledger.py`).
Grade: demonstration — the 3+1 program is designed here, not yet executed.

## 1. Physics question

The flat-space Ledger Theorem (prior work, verified numerically) says:

- parity-even vacuum sign-flips of the Dirac mass book **zero net
  chirality** — contributions of momentum modes k and −k cancel exactly;
- at an aligned level crossing, transfer between the branches is
  **all-or-nothing** with Landau–Zener probability P = exp(−π Δ²/v);
- a uniform winding on a truncated Dirac sea produces a closed-form
  **regulator artifact**, not physics.

Question for the curved program: does cosmological curvature — specifically
an epoch where the effective cosmological term sweeps de Sitter → anti-de
Sitter → de Sitter — change any of this? Concretely: can such a sweep pump
net chirality (or net particle number) out of the Dirac sea, or is the
parity obstruction as rigid as in flat space?

## 2. Conformal reduction: 3+1 → 1+1 per angular mode

Write the FRW metric in conformal time, ds² = a(η)²(−dη² + dΣ²). The 3+1
Dirac operator on a conformally flat background reduces, mode by mode, to
a 1+1 problem:

1. Rescale the spinor: ψ = a^(−3/2) χ. The massless Dirac action is
   conformally invariant, so the kinetic term for χ is the flat one.
2. The mass term is *not* conformally invariant: it picks up the factor
   a(η), giving the effective mass **m_eff(η) = a(η) m**.
3. Separate variables on the spatial slice. On flat slices, Fourier modes
   k; on S³ slices, spinor harmonics with total angular momentum quantum
   number; either way each mode obeys a 1+1 Dirac equation
   i∂_η χ_k = H_k(η) χ_k with

       H_k(η) = k σ_x + m_eff(η) σ_z          (per 2-spinor block)

   where k is the comoving momentum (or the discrete harmonic eigenvalue
   ± (j + 3/2)/R on S³). This is exact, not an approximation — the
   angular problem factorizes.

So the 3+1 spectral-flow computation is a *stack of 1+1 two-level
problems*, one per (k, spin) block, coupled only through the shared
background a(η). That is what makes an η-sweep survey computationally
cheap: the cost is (number of modes) × (ODE steps), embarrassingly
parallel over k.

## 3. Modeling the Λ-sweep

An effective cosmological term Λ_eff(η) that sweeps +Λ → −Λ → +Λ can enter
the fermion problem two ways:

- **Geometrically**, through a(η): but a(η) > 0 always (a metric zero is a
  curvature singularity, not a vacuum flip), so a(η) alone never makes
  m_eff cross zero. Pure geometry therefore *cannot* produce the
  level-crossing physics of the Ledger toy. This is itself a result worth
  stating: **an FRW scale factor modulates the crossing rate but cannot
  create crossings**.
- **Through the vacuum**, via a scalar condensate φ(η) Yukawa-coupled to
  the fermion, whose sign tracks the vacuum energy epoch (dS: φ > 0,
  AdS: φ < 0). Then m_eff(η) = a(η) φ(η) g_Y, and the dS→AdS and AdS→dS
  transitions are genuine mass-zero crossings.

The prototype therefore uses m_eff(η) = a(η) M(η) with M(η) a smooth
double-crossing profile, e.g. M(η) = m0 (1 − 2 sech²(η/τ_s)), and a(η) a
smooth positive profile with a'(crossing) = 0 so curvature enters the
Landau–Zener exponent only through its *value* at the crossing.

## 4. What curvature does to the transfer (the quantitative claim)

At a crossing η_c (where M(η_c) = 0), the local sweep rate is

    v_c = |d m_eff/dη|(η_c) = a(η_c) |M'(η_c)|      (since M(η_c) = 0)

so the per-mode, per-crossing transfer probability is

    P_k = exp( −π k² / v_c ) = exp( −π k² / (a(η_c) |M'(η_c)|) ).

**Curvature rescales the Landau–Zener exponent by 1/a(η_c).** A contracted
background (small a at the crossing, as in a deep AdS excursion) makes
every mode more adiabatic — exponentially *suppressing* transfer — while
an expanded background enhances it. The prototype verifies this scaling
numerically (exponent ratio vs 1/a(η_c), and the flat LZ exponent itself
to 4 decimal places, matching the prior flat-space verification standard).

## 5. The parity obstruction, curved

H_{−k} differs from H_k only by k → −k, and P_k depends on k². An FRW
background is parity-even (a(η) multiplies the mass identically for ±k),
so the signed chirality ledger

    N₅ = Σ_k sgn(k) (transfer at k)

cancels pairwise **exactly**, crossing by crossing, curved or not.
Conclusion carried over from flat space, now with curvature: *no FRW
Λ-sweep, however violent, books net chirality*. Asymmetry requires a
parity-violating structure in the fermion sector itself, e.g.:

- a k-odd term in the mass channel (prototype: m_eff → m_eff + δ sin k,
  a Wilson-like axial term), or
- an axial chemical potential / axion-like θ'(η) coupling, or
- chiral boundary conditions (regulator choice — the flat toy's
  truncated-sea artifact shows how easily a regulator fakes this).

The prototype quantifies the leakage: N₅(δ) per ±k pair, per crossing,
which vanishes as δ → 0 and grows linearly at small δ (the crossing
*times* of the ±k modes split, sampling different a(η) and M'(η)).

## 6. The 3+1 η-sweep survey (design)

- **Grid**: sweep amplitude Λ₀ (sets m0 = g_Y φ(Λ₀)), sweep duration τ_s,
  curvature depth a(η_c)/a(∞), lattice of modes k (or S³ harmonics up to
  j_max). Per grid point: evolve every mode's 2-level ODE through the
  sweep; record per-crossing transfer, Stückelberg phase between the two
  crossings, final occupation, and the signed ledger N₅.
- **Observables**: (i) net particle number pumped per comoving volume
  (parity-even, does NOT cancel — this is energy extraction from the
  sweep, allowed); (ii) N₅ (must be 0 to machine precision — a nonzero
  value flags a regulator bug, the curved analog of the truncated-sea
  artifact); (iii) backreaction estimate: pumped energy density vs the
  vacuum energy driving the sweep — the self-consistency check that
  decides whether the sweep is spectator-level or dynamically relevant.
- **Regulator discipline** (lesson of the Ledger toy): keep the mode
  cutoff parity-symmetric and sweep-independent; verify N₅ = 0 at every
  cutoff before interpreting any asymmetry; any winding imposed on the
  truncated sea must be reported as an artifact with its closed form.
- **Numerics**: interaction-picture integration (dynamic phase removed
  analytically) so the stiff wings cost nothing in accuracy; RK4 with
  step h ≲ 0.2/max|m_eff|; convergence gates: doubling steps and window
  must move P by < 1e-5 (enforced in the prototype's tests).

## 7. Prototype deliverables (implemented)

`src/phase4_curved_ledger.py`, tested by `tests/test_phase4.py`:

1. flat-space LZ transfer verified against exp(−π Δ²/v) to 4 decimals;
2. curved rescaling P = exp(−π Δ²/(a_c v)) verified by exponent ratio;
3. parity-even ledger N₅ = 0 at machine precision, flat and curved;
4. parity-violating δ-term: N₅(δ) quantified (linear at small δ);
5. full dS→AdS→dS double-crossing sweep with Stückelberg interference
   between the two crossings (figure `figures/curved_ledger.png`).
