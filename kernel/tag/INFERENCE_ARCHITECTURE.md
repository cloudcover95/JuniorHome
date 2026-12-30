# JuniorLLM Inference Architecture

Dependency architecture for JuniorHome / JuniorLLM inference,
codified in goldend `inference_arch128` (ecosystem 150). This
document is the JuniorHome-side contract; the goldend module is
the checked registry. Docs only: no runtime behavior changes.

## Invariants

- `train=false` hard everywhere; `model_pull=false`.
- Python stdlib reference is canonical until a C11 kernel is
  licensed by capability probe plus bit-exact parity.
- Candidates never become silent defaults. The legacy scorer
  key remains DEFAULT_POLICY; dual-parity Tanimoto routing is a
  candidate awaiting operator adoption.
- Open weights mount only through the overlay contract
  (manifest, full sha256, host loader, confined paths). Absent
  weights abstain with `weights_absent`; fixture weights stay
  labelled fixture.
- Seals use normalized close shape: `close` + `close_256` +
  `audit_date` + `evidence`. No float, no wall-clock in a seal.
  `close_256` is the record; the 16-hex close is display only;
  trit256 is a non-cryptographic dual-tag candidate.

## Dependency order

Typed edges are `feeds`, `gates`, `seals`, and `probes`. The
validated topological order is:

1. `capability_probe` — safe-FFI probe before native load;
   absent capability is a labelled skip, never a crash or a
   silent fallback.
2. `c11_kernel_rungs` — trit256 digest, scorer popcount, gate
   raw-buffer, prequant bank, MCP/MCE hardening, watts gate.
3. `gamma_quant` — junior_absmean winsor-p95 front-stage; gaia
   I2_S internal, MS export-only; gamma merges only via
   `(capped_sum, n)` under a common full-set cap.
4. `overlay_mount` — open-weights mount contract.
5. `model_stack_block` — fixture-labelled model surfaces.
6. `kv_cache121` — trit-gated KV admission.
7. `plane_interp127` — dataset schematic registry and Q15 RoPE
   plane interpolation with horizon abstention.
8. `jepa_pipe128` — lambda0.5 inference-pipe configuration,
   planned-action predictor, absent weights abstain.
9. `rope_ternary_embed128` — ternary embedding projection;
   honest negative against blind retrieval, not a default.
10. `scorer_modern128` — exact dual-parity Tanimoto candidate
    and integer energy-window routing.
11. `sha_tag_trit256_sealing` — unified sealing discipline.
12. `flagstaff_receipt` — 6-vote AND across the six planes,
    fail-closed, lowercase vote keys canonical.
13. `inference_run_record` — JSONL telemetry schema below.
14. `mcp_read_only` — read-only tools, `write_tools=[]`, bare
    MCE refused, strand-qualified references only.

The graph is validated acyclic; a proposed order that violates
any typed edge is rejected with the offending edges named.

## Inference run-record schema

Schema `juniorllm-inference-run/1`, one JSON object per line,
ingested through the ledger pool. Every row carries:

- `schema`, `node`, `query_shape`, `policy_id`
- `survivors` (stage counts), `abstention` (flag plus reason)
- `cos_vs_persistence_milli` (integer milli-units, never float)
- `weights_state`, `hardware_label`
- `latency_baseline` (`latency_us`, `baseline_label`,
  `baseline_us` — integer microseconds against a named baseline)
- `audit_date`, `evidence`, `train` (always false)

Validation rejects wall-clock keys, floats anywhere in the
record, missing or unregistered evidence labels, unknown nodes,
and `train` other than false.

## Kernel rung alignment

Compile rungs are driven by gathered run-record data, not bench
snapshots: which surfaces run hot in Home environments, at what
abstention rate, under which policy. Each rung enters only with
a capability probe, bit-exact parity against the Python
reference it replaces, and an evidence-labelled measurement.
Watts remain unmeasured until an operator powermetrics run.
