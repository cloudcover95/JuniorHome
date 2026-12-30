# DUAL_PARITY_DISTANCE — pure-distance theory and lean research plan

Kernel/tag surface note. Docs only; no code behavior change.

## Dual-parity pure distance: theory and lean research plan (2026-12-30)

Operator math attributed to the operator: event-horizon folds,
kinematic meteor bias, rain-mesh inference, and the gravity-well /
mesh-fold framing below are the operator's formations, recorded
here as research direction, not as measured results.

### Theory

Pure distance plus open dual parity — signed Tanimoto
`J = (a - d) / U` over signed trit state, exact rational, with flip
parity exact (`J(-q, r) = -J(q, r)`, `|J| = 1` iff `r = +-q`,
disjoint support scores 0, `D = 1 - J` exact) — is a complete
comparison algebra over signed trit state. Any quant inference that
reduces to "distance to an attractor, and does the flip agree" rides
it exactly, with zero float in the decision path:

- **Gravity** fits natively: a gravity well is an attractor vector,
  capture is a distance threshold, the photon-held margin is an
  abstention band, and stellation anchors are reference vectors.
  Rain-mesh already runs this shape — etched versus photon-held by
  gate distance, margin-zero held, never etched.
- **Mesh folds and meteor bias** project continuous state into trit
  space first; distance then decides. The projection is front-stage;
  the decision is pure comparison.

### Boundary

Distance cannot carry everything, and the boundary is load-bearing:

- **Magnitude semantics** (e.g. `q_mark` magnitude, sign kept
  separate from magnitude) are measurements, not comparisons.
- **Continuous dynamics** (bounded AR2, robust-Z) evolve state;
  they feed the quantizer, they are not judged by distance.
- **Exact consensus** (ProfitOracle-style agreement) is a vote over
  outcomes, not a similarity score.
- A continuous force law stays a **labelled analogue** in front of
  the gamma quantizer, never inside the seal. Gravity as
  distance-to-attractor is native; gravity as continuous dynamics
  is front-stage only.

### Architecture

```
continuous front-stage (measure / dynamics / magnitude)
  -> gamma quantize (junior_absmean front-stage contract)
  -> dual-parity distance decides (exact, zero-float)
  -> abstention holds the margin (photon-held, never forced)
```

Legacy scorer `11*dot - 9*ham_L1` gate-320 remains DEFAULT_POLICY
everywhere until the operator's word; dual-parity routing is a
candidate with measured structural wins (identical held-out quality
on a reduced scan window), not a silent default. Candidates never
become defaults without explicit direction. Train=false hard.

### Lean research plan (non-obtrusive, docs-first)

1. **Gravity-attractor distance bench.** Attractor-distance outcomes
   versus rain-mesh gate outcomes on corpus5445 and the frozen
   finance lakes (1,935 rows, q>=0.85 zero — etch never fired there;
   report that plainly). Held-out split, labelled, deterministic
   rerun, normalized close shape.
2. **Stellation anchor routing candidate.** Anchor-distance routing
   head-to-head against legacy DEFAULT_POLICY on held-out data:
   quality at rank 5, MRR, survivors scanned, abstention rate.
   Candidate only; adoption is the operator's call.
3. **Abstention band calibration.** Margin sweep around the capture
   threshold: coverage versus accuracy tradeoff curve, margin-zero
   always held. No eval-tuning of the operating point; report the
   curve, operator picks.
4. **C11 popcount kernel alignment.** Distance decision is bit-plane
   popcount over gaia I2_S packing; align with the scorer popcount
   ranking rung of the compile-into-C order, licensed only after
   bit-exact parity against the Python stdlib reference and a
   capability probe (absent = labelled skip, never crash, never
   silent fallback).

Every number carries its baseline and evidence label
(measured-here / operator-measured / external). Synthetic data
labelled at source. MIT.
