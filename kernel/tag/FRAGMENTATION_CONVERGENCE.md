# Fragmentation convergence — patch specification

Audit date 2026-12-30, evidence measured-here unless labelled.
MIT. Protocol `goldend-osai-omega/1`, rate 0.05, loopback
127.0.0.1 only. Flags false everywhere: mint, socket, fetch,
model_pull, ue5_launch, ml_kem, train.

This document codifies the convergence queue for the known
fragmentation surfaces in JuniorHome, with a per-item patch
specification. It patches nothing by itself: each item lands
file-by-file with its own parity proof, candidates never become
defaults without the operator's word, and history is never
rewritten. Archive, never delete.

## Compiled passed base (verified at repo head)

The following kernel/tag modules are landed and are the base
every convergence patch builds on:

- `kernel/tag/sha_tag.py` — unified sealing form:
  `close_256 = sha256(prev_256 | canonical sorted JSON body)`,
  16-hex `close` is display alias only and rejected as identity,
  wall-clock rejected at any depth, legacy A/B/C/D construction
  verifiers read-only forever so old chains verify indefinitely.
- `kernel/tag/capability_probe.py` — crash-safe capability
  probe: safe FFI check before loading any native library whose
  init can abort the interpreter; absent capability is a
  labelled skip, never a crash, never a silent fallback.
- `kernel/tag/tag_tools.py` — read-only tag close/verify,
  legacy verify, and status surfaces with MCP descriptors and
  an empty write-tool set.

## Convergence queue

### (a) canonical_close definition sites

Census: 15 `canonical_close` definition sites under 4
incompatible constructions (A-bytes, A-str, B `"||"`, C `"|"`,
plus the gaia_bus hex-decode variant D with silent fallback,
imported by 93 files). Identical inputs produce distinct
closes; cross-verify fails 18 of 20 construction pairs.

Patch specification, per site, in order:

1. Reproduce the site's current construction on fixed vectors
   and record its close outputs as the baseline.
2. Replace the local definition with an import of the unified
   form from `kernel/tag/sha_tag.py`; keep the legacy verifier
   for that construction read-only so historical chains still
   verify.
3. Prove parity: new closes match the unified form byte-exact
   on the same vectors; legacy closes still verify through the
   legacy path; tampered bodies fail both paths.
4. Seal the slice in normalized shape (close + close_256 +
   audit_date + evidence) and stage it for operator release.

No site migrates without its cross-verify parity proof.

### (b) Desktop server generations

The desktop server exists in two generations (lane tree and
main) and neither tree contains the other; a wholesale commit
either way regresses the other side.

Patch specification: endpoint inventory diff between the two
generations, per-endpoint classification (main-only, lane-only,
divergent), then a staged port plan moving lane-only endpoints
onto main one surface at a time, each with endpoint-parity
checks before and after. Server-generation reconciliation
remains an operator decision; this queue prepares the
inventory, it does not pick a winner.

### (c) numpy / mlx probe-gating

Census: numpy imported in 73 files, mlx in 27 files. These are
the real external surfaces; the rest of the import census top
is intra-repo packages.

Patch specification, per file: classify the import as
hot-path, optional accelerator, or incidental; route optional
accelerators behind `kernel/tag/capability_probe.py` so absent
or crash-prone native stacks degrade to a labelled skip with
the Python reference canonical; hot-path uses stay until a
compiled kernel proves bit-exact parity. No silent fallback:
every skip is named in the receipt.

### (d) juniorctl MS-map translate-at-boundary

Measured defect (juniorctl120 bench, close `d3e0736c7f5b43b5`,
rerun-stable): the juniorctl source `pack_i2s_hex` code map
{-1:0, 0:1, 1:2} is the MS map, not gaia I2_S {0:0, +1:1,
-1:2}, yet the result is named I2_S with no mode label. On 6
probe vectors the source equals MS packing byte-exact 6/6 and
gaia on 0 nonzero vectors; cross-decoding source bytes as gaia
flips the sign of every nonzero trit (23 sign flips across the
6 vectors). The lane validator rejects only 0b11 lanes, which
are illegal in both maps, so the divergence is silent.

Exact proof summary: translating at the boundary
(MS -> gaia) reproduces the canonical gaia bytes byte-exact on
6/6 vectors, and gaia-unpack of the translated bytes recovers
the exact original trits. Patch specification: either label
the source pack MS export at its boundary, or translate at the
boundary with the proven translation; candidate only, never
wired silently, adoption is the operator's call.

### (e) Portal model-name labels

Portal documentation presents model names that are unverifiable
in the absent JuniorLLM overlay, and at least one licence line
is wrong. Patch specification: relabel unverifiable names as
adaptation targets, correct licence lines to the actual terms,
and mark every overlay-dependent surface absent until weights
are supplied. No model name may imply an external model that
does not exist locally.

### (f) Chronus-to-Chronos migration

Chronos is canonical (Land kingdom, 22-ledger Gaia Bus
partition); Chronus is a superseded alias recorded with its
history intact. Patch specification: inventory functional ids
of the chronus_veto / COMMIT_TO_CHRONUS / SEALED_BY_CHRONUS
class, migrate new surfaces to Chronos spelling, and keep
legacy read-compatibility so historical records resolve.
Prior commits and stage docs keep the alias as record.

## Standing rules

- One queue item per slice, smallest additive patch, baseline
  reproduced before any change.
- Deterministic closes exclude wall-clock; normalized close
  shape for every new record.
- Candidates never become defaults without the operator's
  word; held decisions wait.
- Zero automated git commits from scheduler lanes; convergence
  slices stage release-cut-ready and land only on explicit
  operator release.
