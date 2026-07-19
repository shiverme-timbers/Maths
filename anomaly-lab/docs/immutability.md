# What is actually immutable in this pipeline

An audit of every result in RESULTS.md by *epistemic layer* — what kind of
statement it is, what could ever change it, and in what sense "immutable"
can be claimed and proved. The invitation to challenge immutability is
taken literally: each layer below names the transformation class under
which its statements are invariant, because **immutability is never
absolute — it is always relative to a class of admissible transformations
and a proof system**. What follows sorts our results into four layers of
decreasing rigidity, and proves the top layer in the strongest sense
available to a numerical experiment.

## Layer 0 — theorems of the discrete model (proved, and machine-exact)

**The Ledger Theorem, discrete curved version.** For every mode pair
(k, −k) of H_k(η) = Δ_k σ_x + m_eff(η) σ_z with Δ_{−k} = −Δ_k:

    σ_z H_k(η) σ_z = −Δ_k σ_x + m_eff σ_z = H_{−k}(η).

Conjugation by the constant unitary σ_z maps solutions of the k-equation
to solutions of the −k-equation, maps the adiabatic branches of H_k at
each endpoint to the corresponding branches of H_{−k}, and preserves all
transition amplitudes' magnitudes. Hence P_{−k} = P_k **exactly**, for
*any* background a(η), *any* condensate M(η), *any* sweep. The signed
ledger N₅ = Σ_k sgn(Δ_k) P_k vanishes term-pair by term-pair. This is not
a numerical observation; it is a two-line theorem, and the FRW background
cannot touch it because a(η) enters both members of the pair identically.

**The theorem survives the passage from ℝ to floating point.** The
conjugation acts on the computed trajectory by negating specific real
components. IEEE-754 negation is exact, and every operation in the
integrator commutes with those negations under round-to-nearest
(fl(−ab) = −fl(ab) and fl(−a−b) = −fl(a+b), because the rounding
function is symmetric about zero — ties-to-even decides by mantissa
magnitude, which is sign-blind). Therefore the computed P_{−k} and P_k
are **bit-identical**, at every step count, at every precision. The
measured N₅ = −9×10⁻¹⁶ rather than exactly 0.0 is entirely the
summation order of the final reduction over 24 terms of size ~0.8 —
the pairwise cancellations themselves are exact. This is the strongest
meaning of "immutable" a numerical experiment can host: invariant under
the symmetry, under the discretization, *and under the arithmetic*.

What CAN mutate it (and is therefore part of the theorem's statement,
not a violation): breaking the pairing itself — a k-odd term (measured:
N₅ = −0.0294 δ), chiral boundary conditions, or a parity-asymmetric mode
truncation. The flat toy's regulator artifact (−1.9740) lives exactly
here: a theorem *about a chosen truncation*, rock-solid within it,
freely mutable by choosing a different regulator. Regulator artifacts
are Layer-0 statements about Layer-3 choices — which is what makes them
dangerous when unlabeled.

**A second Layer-0 statement, made executable:** the GLS H0 is exactly
independent of the reference H0_ref, because changing the reference
shifts every residual by the same constant, which the offset column
absorbs identically (a one-line consequence of linearity). This is
enforced as a machine-precision test (`test_h0ref_invariance`), i.e.
immutability turned into a regression gate.

## Layer 1 — asymptotic laws (exact only in a limit, corrections measurable)

The Landau–Zener formula P = exp(−πΔ²/v) is exact for the idealized
linear sweep; for our tanh profile it carries finite-(Δ/m0)² corrections,
which the pipeline *resolves*: measured deviation 7×10⁻⁶ at Δ = 0.5,
m0 = 50, against integrator convergence of 2×10⁻⁷. Same layer: the
continuum mode-sum closed form n = v^{3/2}/(8π³) (verified to 0.02%),
and its phase-averaged double-crossing analog (verified to 5%, the gap
being real interference, not error). These laws are "immutable" only as
limits; the pipeline's job is to know the distance to the limit.

## Layer 2 — statistical inference (exact given the model, contingent given the world)

The GLS estimates (H0 = 73.42 ± 0.26, α = 0.0053 ± 0.0153) are *exact*
functionals of (data, covariance, model) — the linear algebra admits no
approximation error. But their meaning is contingent on the modeling
layer: Ω_m fixed (Phase 2a showed the α inference is hostage to it), the
covariance believed, the SH0ES calibration inherited. Immutable here:
the *functional* (the map from assumptions to numbers, pinned by tests).
Mutable: the assumptions. The honest unit of scientific progress at this
layer is the *sensitivity derivative* — dα/dΩ_m = 0.81 is more durable
knowledge than α itself.

## Layer 3 — conventions (choices wearing the costume of results)

Regulators, priors, reference values, band rectangles standing in for
likelihood contours, the ladder of z_max cuts, uniform-in-log anchor
placement. Nothing here is true or false; it is declared. The pipeline's
discipline is that every Layer-3 choice is recorded in LOG.md and its
fingerprints hunted for in the audits (step-size scans, convention scans,
regulator symmetry checks). A Layer-3 choice that changes a conclusion
must be promoted into the conclusion's statement — as with the
survival-conditioning of the Everpresent-Λ successes.

## The inversion worth stating

The customary hierarchy puts "hard data" above "mere theory". This audit
inverts it: the most immutable objects in the entire program are two
*symmetry arguments* (the parity ledger and the reference-invariance),
which hold bit-exactly on any background; the data-facing numbers are the
most contingent, riding on Layer-3 choices like Ω_m. That inversion is
the practical content of the Ledger Theorem for the cosmology program:
any future claim of cosmological chirogenesis from a Λ-sweep must
identify its parity-violating structure and its rate gradient explicitly
— or it is reporting its regulator.
