# QUANT_AUDIT120 — trit quant inference, no-SVD, packing audit

Scope: all 28 registry modules (local clones) + goldend + bench.
Method: stdlib pattern scan (bench/quant_audit120_bench.py,
results bench/results/quant_audit120.json). Own-surface counts;
legacy/vendor dirs excluded by name. JuniorHome clone is the
pinned e8da99c snapshot — live main has advanced past it, so
JuniorHome rows are labelled snapshot, not live.

## Headline numbers
- Modules present 28/28. junior_absmean present in only 5 modules
  (JuniorHome 336, goldend 151, JuniorStock 2, Land 1, Sea 1) —
  the front-pack contract is concentrated in the core, thin at
  the module edge.
- Packing: I2_S references everywhere (JuniorHome 4786, goldend
  543, JuniorQuant 181, JuniorStock 144); base243/BITCOS/CSR/
  block_adaptive live almost only in goldend (81/96/15/5) and
  JuniorHome docs (15/13/7/0). STARS adaptive layouts have NOT
  propagated to module repos — the main optimization gap.
- Tanimoto: only goldend (29) carries it on own surface; the
  parity_tanimoto120 injection went to web3node inference/
  (06f9fc28) after this clone snapshot, so web3node shows 0 here.
- Gate -320: JuniorHome 16, goldend 108; zero module repos.

## No-SVD findings (JUNIOR_SVD=0)
- 62 svd-pattern hits own-surface, classified:
  * goldend 3 = the ecosystem scanner's own forbidden-token list
    + tests. Not calls. CLEAN.
  * JuniorHome snapshot 22: legacy physiomanifold surfaces
    (omni_svd_tda.py, tda_svd_core/manifold_collapse.py,
    web3node/svd_metal.py, rsvd_metal.py, svd_residual_tick.py,
    ph_infer.py) — pre-gate code; the repo also carries 38
    JUNIOR_SVD gate mentions and an SVD_AUDIT.md, so the gate
    exists but the legacy surfaces remain in-tree, labelled
    legacy, not wired into the trit scorer path.
  * JuniorStock 16: sdk/blackbox/math/pipelines + physiomanifold
    tda_svd_core (koopman_market, manifold_collapse) — same
    legacy pattern, no JUNIOR_SVD gate mentions in-repo (0).
  * web3node 7: all inside JuniorCloud_Omni/jc_omni legacy omni
    layer (omni_math, jcllc_profit_simulator, r1_environment);
    the modern inference/ slices are SVD-free.
  * BitNet-mlx 2 (proprietary_blackbox, manifold_quantizer),
    JuniorAGI_SDK 4, others 0-1 each.
- Verdict: the no-SVD invariant holds on the active inference
  path (goldend + modern slices + MemSys/JuniorHome live rails);
  SVD survives only in labelled legacy/physiomanifold surfaces.
  No silent SVD in TDA: TDA-named SVD files are the legacy
  physiomanifold copies, flagged here for Cloud disposition
  (archive-label or gate), not silently deleted.

## Pylibs / storage (from the same scan)
- numpy in 15 modules, pandas in 11, parquet/pyarrow patterns
  in 16 — concentrated in quant/legacy surfaces (JuniorStock
  ledger already has the stdlib JSONL replacement e5d8dd52;
  JuniorQuant tensor_utils is next in the migration queue).
- Parquet pattern hits in JuniorHome (52) and JuniorEngrTools
  (62) are mostly docs/veto mentions + legacy surfaces; the
  JSONL-only storage rule holds on goldend (33 hits are the
  audit/veto strings themselves).

## Trit packing optimization gaps (ranked)
1. Propagate STARS layouts (base243/BITCOS/CSR/block_adaptive)
   from goldend into module repos — currently goldend-only.
2. Tanimoto two-stage rerank (MemSys 0.5315 candidate) exists
   only in goldend/JuniorMemSys report, not in module code.
3. junior_absmean front-pack absent from 23/28 module repos;
   several roll their own quantization (BitNet-mlx manifold
   quantizer, JuniorPiPython numpy-heavy 19 imports).
4. SVD legacy surfaces need explicit gate-or-archive labels in
   JuniorStock (no JUNIOR_SVD mentions) and web3node omni layer.

Protocol goldend-osai-omega/1, JUNIOR_SVD=0, trit-only.
Generated 2026-12-30, Phoenix bench (x86 VM), watts=false.
