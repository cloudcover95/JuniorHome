/* JuniorHome modern pair — Domain Layer data: JuniorMCE rails +
   registry modules. Pure data + pure resolution functions; no DOM,
   no persistence. MIT. goldend-osai-omega/1. */
(function (w) {
  "use strict";
  var RAILS = [
    { id: "filters", name: "Filters", items: [
      "stellation view-space filter (stell-02 fixed view)",
      "horizon gate -320 (zero-FN energy window)",
      "soft-meteor native centroids (candidate, not default)",
      "symmetric transform rule: same filter both sides"] },
    { id: "temporals", name: "Temporals", items: [
      "gaia_tick zoom damping (0.97x, floor 0.35)",
      "temporal replay drift = 0 (automate_4b_campaign)",
      "JEPA drift L = d_H(z_hat, z)/64"] },
    { id: "actives", name: "Actives", items: [
      "Track A in-house ternary (Pontus)",
      "Track B gated local teacher (Prometheus)",
      "Track C deterministic fallback (Gaia)",
      "no silent A/B cross-fallback; swarm Flagstaff vote"] },
    { id: "packers", name: "Packers", items: [
      "STARS layouts: I2_S hot / base243 / BITCOS / CSR",
      "block-adaptive 256-trit (TPK1 v1.3.0)",
      "gemipacker block_adaptive mixed-z",
      "pack chain close_256, MANIFEST-<stem>.json"] },
    { id: "converters", name: "Converters", items: [
      "mesh/CAD router: OBJ STL PLY glTF GLB DXF SCAD G-code",
      "conversions inventory 3546 files, 1442 production",
      "GLB stdlib parse-verified (not Blender-render claim)"] },
    { id: "harness", name: "Harness / MCP", items: [
      "JuniorMCE MCP stdio read-only (FieldCore StoneField96)",
      "trit MCP kernel tools (write_tools=[])",
      "MCP 2026-07-28 automation gate + ET scheduler"] },
    { id: "pipelines", name: "Pipelines / GEP", items: [
      "GEP channels Fetch6 MemSys5 Omega7 Drive17 AGI15",
      "local_workflows DAG: 22 lanes Track A/B/C",
      "dual-window MemSys x Fetch culling (STOP_REDUNDANT_LOOP)"] },
    { id: "fieldcore", name: "FieldCore x StoneField", items: [
      "FieldCore n=32 cap=64 trit-energy tick (hot ring)",
      "StoneField96 cycle/seed/pack cold anchor",
      "JuniorDeck .trit/pin_core.toml + mcp.toml (last commits d9f4192/d1fbe05)",
      "deck pages: deck.html Goldend Control, field.html StoneField"] },
    { id: "receipts", name: "Receipts", items: [
      "close_256 chain (16-hex is display alias only)",
      "Flagstaff 6-vote AND gate",
      "fleet_bundle HMAC operator key (not signed in bench)"] }
  ];
  var MODULES = [
    [1,"JuniorHome","os","live"],[2,"BitNet-mlx","os","live"],
    [3,"FrameForge2D","media","live"],[4,"JuniorCoach","notes","live"],
    [5,"JuniorMemSys","vault","live"],[6,"JuniorFetch","os","live"],
    [7,"JuniorOmega","os","live"],[8,"JuniorEngrTools","cad","live"],
    [9,"JuniorClimbs","notes","live"],[10,"JuniorStock","stock","live"],
    [11,"JuniorQuant","stock","live"],[12,"stocksnode","stock","live"],
    [13,"web3node","os","live"],[14,"JuniorSOL","stock","live"],
    [15,"AGI_SDK","os","live"],[16,"JuniorAGI_SDK","os","live"],
    [17,"JuniorDrive","os","live"],[18,"crispy-mouse","media","probe-only"],
    [19,"JuniorPoker","notes","live"],[20,"JuniorPython-Suite","os","live"],
    [21,"JuniorPiPython","os","cooling"],[22,"JuniorPiThon","os","cooling"],
    [23,"FrameForge","media","gated"],[24,"JuniorCloud","os","profile"],
    [25,"JuniorSolana","stock","archived"],[26,"JuniorLand","os","live"],
    [27,"JuniorSea","os","live"],[28,"goldend","os","live"]
  ].map(function (r) { return { slot: r[0], name: r[1], plane: r[2], pin: r[3] }; });
  var PLANES = ["os", "vault", "notes", "media", "cad", "stock"];
  var PINOUT = {
    mcu: "RP2040 (GPIO 0-29, ADC 26-29)",
    rows: "8x8 MX rows GPIO 0-7", cols: "8x8 MX cols GPIO 8-15",
    padRows: "4x4 pad rows GPIO 16-19", padCols: "4x4 pad cols GPIO 20-23",
    adc: [ [26, "gain"], [27, "filter"], [28, "tempo"], [29, "mix"] ],
    display: "10.1 in DSI (not GPIO)",
    mux: "FUNCSEL SIO/PIO; AINSEL 0-3 knobs; DMA 12 ch DREQ 36",
    flags: { trit_mcu: false, dma_present: false, live: false,
             synced: false, flashed: false },
    package: ["JuniorLLM", "AGI_SDK", "OSai JuniorOS", "web3node obsidian"],
    osai: "OSai note / step; gamma filter clock mix" };
  w.JCRails = { rails: RAILS, modules: MODULES, planes: PLANES, pinout: PINOUT,
    byPlane: function (p) { return MODULES.filter(function (m) { return !p || p === "all" || m.plane === p; }); },
    search: function (q) { q = (q || "").toLowerCase();
      return MODULES.filter(function (m) { return m.name.toLowerCase().indexOf(q) >= 0; }); } };
})(window);
