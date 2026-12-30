/* JuniorHome modern pair — Domain Layer: local model array,
   injections, data streams. Pure data. Sources labelled inline:
   blueprint (schematic), reported, measured, candidate. */
(function (w) {
  "use strict";
  var MODELS = [
    { name: "JuniorLLM-Trit-3B", kind: "decoder-only ternary transformer",
      source: "blueprint schematic 2026-12-30 (paper, not built)",
      spec: "32k vocab, RoPE, Trit-MQA, Trit-FFN/SwiGLU, RMSNorm, add/sub only",
      footprint: "~1.2 GB claimed at 1.58-bit (schematic claim, unverified)",
      latency: "<12 ms/token claimed (schematic claim, unverified)",
      status: "private overlay absent — slot=None, never invented" },
    { name: "BitNet 4B config (Track A target)", kind: "in-house ternary",
      source: "memsys_bitnet120 bench config",
      spec: "vocab 32768, dim 3072, 32 layers, 3,221,225,472 ternary params",
      footprint: "TQ2_0 0.844 GB reported; I2_S embedding 8x vs FP16 measured",
      latency: "108 tok/s theoretical at 4B (scaling table, not measured)",
      status: "unproven at scale — STE small-model only" },
    { name: "STE ternary (measured small)", kind: "training probe",
      source: "Phoenix-measured 2026-12-27",
      spec: "856,160 params, STE quantizer",
      footprint: "ppl 1042 -> 181.45 measured",
      latency: "398.7 tok/s CPU (measured, small model only)",
      status: "measured — does not extrapolate to 4B" },
    { name: "JuniorJEPA lambda0.5", kind: "JEPA/SIGReg inference",
      source: "Phoenix-measured, two seeds",
      spec: "const lambda0.5 strict pick, SIGReg -27.1% / -29.2%",
      footprint: "ppl 42.53 / 43.14, no ppl-gain claim",
      latency: "n/a (formation bench)",
      status: "candidate — no silent default; lambda0.75 tradeoff open" }
  ];
  var INJECTIONS = [
    "Track A in-house ternary (Pontus) — no external teacher",
    "Track B gated local teacher (Prometheus) — model_pull=false",
    "Track C deterministic fallback (Gaia) — no silent A/B fallback",
    "SceneForge generator injection: model-agnostic, is_4b=false",
    "GEP channels: Fetch6 MemSys5 Omega7 Drive17 AGI15",
    "Skill-Pin & Kinship Tree Router (Stage 04 runtime, schematic)"];
  var STREAMS = [
    { name: "corpus5445 (canonical)", state: "live — full@5 0.5209" },
    { name: "candidate6097", state: "not adopted — full@5 0.5148" },
    { name: "WikiText shard0", state: "present x2 in Drive (duplicate)" },
    { name: "WikiText shard1", state: "MISSING — do not train labelled full" },
    { name: "WEB3_FINANCE_LAKE", state: "1,935 rows legacy API data; etch never fired (q>=0.85 zero rows)" },
    { name: "Drive packs stream", state: "packs95-118 verified; pack119 staged" }];
  var FLAGS = ["mint", "socket", "fetch", "model_pull", "ue5_launch",
               "ml_kem", "train"];
  var OVERLAY = {
    name: "JuniorLLM companion overlay", slot: "None",
    state: "absent",
    placement: "spec goldend overlay121 / mount JuniorHome runtime / artifact private JuniorLLM repo (absent, never packed, model_pull=false)",
    entries: [],
    mount_votes: ["manifest_complete", "hashes_verified",
      "plane_private", "no_pull_required",
      "portal_registerable", "operator_present"],
    mcp_tools: ["overlay_status (read)", "overlay_verify (read)"],
    mount_via: "local admin only — never an MCP write (JuniorMCE read-only by construction)",
    portal: "Track A registration only when mounted AND a host loader is supplied; otherwise deterministic fallback, no silent cross-fallback" };
  w.JCModels = { models: MODELS, injections: INJECTIONS,
                 streams: STREAMS, flags: FLAGS, overlay: OVERLAY };
})(window);
