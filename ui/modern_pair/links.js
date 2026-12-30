/* JuniorHome modern pair — Domain Layer: MCP surfaces, module
   linking, numeric ports (F16/F32/INT8/I2_S/base243). Pure data. */
(function (w) {
  "use strict";
  var MCP = [
    { name: "JuniorMCE MCP (stdio)", scope: "FieldCore + StoneField96 read-only tools",
      state: "codified — write_tools=[] in trit MCP surface" },
    { name: "trit MCP kernel tools", scope: "gate/horizon/absmean over loopback",
      state: "sqlite3.h absent on bench host — trit_mcpd skipped, labelled" },
    { name: "github-mcp-server", scope: "repo read/write via GitHub App",
      state: "config drift: Drive config /usr/local/bin vs Homebrew /opt/homebrew/bin v2.4.1" },
    { name: "MCP 2026-07-28 automation gate", scope: "JuniorMCE harness scheduling",
      state: "ET scheduler; register-before-first-run" }];
  var LINKS = [
    { from: "JuniorFetch", to: "JuniorMemSys", via: "GEP Fetch6/MemSys5 dual-window cull" },
    { from: "JuniorMemSys", to: "JuniorOmega", via: "GEP Omega7 clone gates held" },
    { from: "JuniorDrive", to: "SceneForge", via: "winsor_p95_i2s filter parity exact" },
    { from: "web3node", to: "SceneForge", via: "sceneforge_rails120 StoneField96 rail" },
    { from: "web3node", to: "JuniorStock", via: "inference slices (rain/omni/parity/stellation)" },
    { from: "JuniorStock", to: "JuniorQuant", via: "quant brain ledgers (stdlib JSONL chain)" },
    { from: "JuniorLand", to: "JuniorSea", via: "LandSea composite slot=None probe-only" },
    { from: "goldend", to: "all modules", via: "goldend-osai-omega/1 receipts, Flagstaff 6-vote" }];
  var PORTS = [
    { name: "I2_S port", bits: "2 bits/trit stored (1.58 logical)",
      use: "hot weights, MemSys index (87,120B / 5445 rows dim64)",
      rule: "gaia internal {0:0,+1:1,-1:2}; MS export labelled" },
    { name: "base243 port", bits: "5 trits/byte (~1.6 bpw)",
      use: "cold/archive blocks, block-box winner on dense blocks",
      rule: "right-pad final group; roundtrip verified" },
    { name: "F16 port", bits: "16-bit float",
      use: "embedding table reference (201,326,592B at 4B config) — comparison surface only",
      rule: "I2_S is 8x smaller; F16 never the storage default" },
    { name: "F32 port", bits: "32-bit float",
      use: "accumulator/scale side (junior_absmean scale, JEPA floats)",
      rule: "floats live at the scale, never in the packed path" },
    { name: "INT8 bypass", bits: "8-bit int accumulator",
      use: "Stage 03 FP16/INT8 accumulator bypass (schematic)",
      rule: "blueprint surface — bypass only, weights stay ternary" },
    { name: "F64 port", bits: "64-bit float",
      use: "audit/reference only (parity proofs, offline reconciliation)",
      rule: "never in the scoring path; results re-derived in integer trit math" },
    { name: "Base dims", bits: "dim64 canonical route space",
      use: "route keys 11*dot - 9*ham at dim64; stellation views fold to dim64",
      rule: "other dims are views, never separate scoring spaces" },
    { name: "BITCOS/CSR ports", bits: "bitmap+signs / sparse positions",
      use: "block-box winners on sparse blocks (19/20 csr on seeded sparse)",
      rule: "per-block argmin by exact byte cost, never by scoring key" }];
  var BASES = [
    { name: "osai", kind: "base core", note: "protocol core goldend-osai-omega/1 - gates + Flagstaff; not a slot" },
    { name: "junioros", kind: "base core", note: "OS plane base; slot held by JuniorHome" },
    { name: "juniorstonefield", kind: "component", note: "StoneField 12x8 cold anchor inside SceneForge/Omega" },
    { name: "juniorastra", kind: "web3node inference", note: "terrain -> StoneField binning; usgs_fetch=false; probe-only" },
    { name: "juniornavmesh", kind: "web3node inference", note: "deterministic BFS pathing over trit cost grid; probe-only" },
    { name: "juniorxr", kind: "web3node inference", note: "sensing frames -> junior_absmean trit filter; probe-only" }];
  var PURITY = [
    { rule: "No unlabelled synthetic data in training or scoring",
      state: "ENFORCED - corpus5445 audit: 5,445/5,445 records file-derived (path + sha256); 0 unlabelled synthetic (purity_gate120)" },
    { rule: "Synthetic surfaces carry their label at the source",
      state: "JEPA synthetic_reproduce labelled not-a-benchmark; jepa_train rows event=jepa_synthetic; GEP synthetic labelled not-a-learned-claim; seeded mocks labelled fallback" },
    { rule: "Synthetic word in a record != synthetic record",
      state: "88 corpus records discuss synthetic data in real source files - provenance holds on all 88" },
    { rule: "Ledgers close-chained, schemas censused, never silently skipped",
      state: "shard ledger chain ok; chat ledger 51 rows (50 numeric + 1 filename schema, censused); drive deployments 32/32 verified" },
    { rule: "MCE gate is read-only",
      state: "JuniorMCE write_tools=[]; osai/mce write_ledger=False on all calls; no MCE write path audited" },
    { rule: "External figures are reported, never measured claims",
      state: "Antigravity/M4 figures labelled reported-not-Phoenix-measured; watts unmeasured" }];
  var PIPES = [
    { pipe: "config/variant_pipes.toml", state: "MISSING - declared in mcp.toml [registry], file absent" },
    { pipe: "per-module /api/<slug>/status", state: "MISSING 28/28 - live surface is subsystem endpoints only; module Refresh uses compiled fallback (labelled)" },
    { pipe: "registry mcp interface", state: "declared 3/28 (JuniorHome, BitNet-mlx, JuniorCoach); GEP pipes 5 modules the registry does not declare" },
    { pipe: "in_tree_binding omni_svd_tda.py", state: "COLLISION - binds slots 2 + 5 (legacy SVD-named engine, see SVD redundancy archive)" },
    { pipe: "in_tree_binding ports/osai/catalogue.py", state: "SHARED - binds slots 8, 18, 19, 21, 22" },
    { pipe: "in_tree_binding kernel/ui/envelope_parity.py", state: "SHARED - binds slots 26, 27, 28" },
    { pipe: "companion_overlay JuniorLLM", state: "DECLARED, ABSENT - overlay slot=None, never invented" },
    { pipe: "mcp.toml toggles (juniorosai bases)", state: "6 unslotted names; dispositions in juniorosai_base120" }];
  w.JCLinks = { mcp: MCP, links: LINKS, ports: PORTS, bases: BASES, purity: PURITY, pipes: PIPES };
})(window);
