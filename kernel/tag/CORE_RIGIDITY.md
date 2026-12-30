# Rigid Core Contract — JuniorHome surfaces

<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 JuniorCloud LLC (cloudcover95). -->

Debloat direction (2026-12-30): JuniorHome Python converges
toward rigid research full-functioning cores. Non-destructive:
archive, never delete; additive commits; legacy chains verify
legacy forever.

## The contract

New core code (kernel/, ports/ core surfaces, brain/) obeys:

1. **Stdlib only.** New core modules import only the Python
   standard library plus intra-repo packages. External surfaces
   (numpy, mlx) are optional, labelled, and capability-probed
   before any import that can abort the interpreter
   (`kernel/tag/capability_probe.py`); absent capability is a
   labelled skip, never a crash, never a silent fallback.
2. **One close form.** New seals use `kernel/tag/sha_tag.py`:
   `close_256 = sha256(prev_256 | canonical sorted JSON body)`,
   stored in full; 16-hex is display alias only and is rejected
   as chain identity. The fifteen legacy `canonical_close`
   definition sites converge file by file (order in
   `kernel/tag/README.md`); existing chains keep verifying
   under their legacy construction.
3. **No float, no wall-clock in seals.** Sealed bodies carry
   integers, strings, and nested structures only; deterministic
   reruns reproduce closes exactly.
4. **Normalized close shape.** Every new results record carries
   `close`, `close_256`, `audit_date`, and `evidence`
   (measured-here / cloud-measured / antigravity-measured /
   external-unmeasured / fixture / synthetic). Historical
   records are reported, never silently rewritten.
5. **Flags hard false.** mint, socket, fetch, model_pull,
   ue5_launch, ml_kem, train — as declared in `.trit/mcp.toml`.
   Loopback 127.0.0.1 only, rate 0.05, protocol
   goldend-osai-omega/1.
6. **Trit-only hot paths.** JUNIOR_SVD=0; SVD surfaces are
   legacy-quarantined or replaced, never wired into scoring,
   routing, or TDA. junior_absmean is never renamed; gaia I2_S
   is the internal wire ([0,1,-1,0] -> 0x24), MS layout is
   labelled export only (0x49).
7. **Archive, never delete.** Dated seal scripts and superseded
   surfaces move to archive form with a manifest index; history
   is preserved, bloat leaves the runtime tree.
8. **Read-only MCP.** Tag/status tools are read-only by
   construction (`kernel/tag/tag_tools.py`, write_tools=[]);
   bare "MCE" is refused, strand-qualified only.

## Census at adoption (2026-12-30, measured)

2,921 Python files, 334,501 LOC. Largest mass: scripts/
(1,035 files, Advance seal churn), web3node/ (817), root (424),
ports/ (202), kernel/ (153). canonical_close definitions: 15.
SVD-mention files: 98, active-call candidates: 6
(legacy-guarded). External imports: numpy 73 files, mlx 27.

## Convergence order

Seal-script archival with manifest index; canonical_close
file-by-file convergence; capability-probe gating of numpy/mlx
surfaces; SVD candidate classification; C11 kernel rungs
(trit256 digest, scorer popcount, gate raw-buffer, prequant
bank) licensed by bit-exact parity against the stdlib
reference, which remains the oracle and stops running hot.
