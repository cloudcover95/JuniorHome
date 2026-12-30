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

  w.JCLegacy = [
   {name:"JC Swarm Emulator", src:"Notion: jc swarm emulator (v300+ AttnRes)",
    body:"AttnResSwarmAgent: attention-residual belief update over FIFO history blocks (cap 20, block 8); SwarmEmulator consensus sprint over spot/vel/acc, 12-step projection, bull/bear confidence at +/-2%, entropy = std. Legacy numpy code, recorded not ported; the svd_dev input is a legacy-named field - JUNIOR_SVD=0 stands."},
   {name:"FSD Heart / QuartzMemoryManifold", src:"Notion: fsdheart",
    body:"5D quartz glass store (Node, Timestamp, Freedman_Distance, Q_Mark, Bias_Theta), etch threshold q>=0.50, holographic read at min intensity. Legacy defects on record (117 audit): ring wrap loses entries, etch accepted q=inf, q_mark sign-blind. Modern counterpart: rain_mesh117 sign/magnitude separation + the shard ledger. Not revived as-is."},
   {name:"Sov Globe HTML", src:"Notion: sov globe html (.html patched -live; grok4.4 v00 / gemini v00)",
    body:"Globe + kinematic pipeline UI surface. FOUND in Drive: sov_globe.html newest copy 23,220B, MD5 verified on download (bench/legacy_notion120), title JC-SDK Sovereign Hegemon Lens, zero external refs (zero-CDN clean), 0 SVD mentions. Older duplicates exist in Drive; canonical pick pending. (fetch 2026-12-30 returned no readable content); this panel is a registry placeholder until the file lands via Drive or chat. Praise quotes on the Notion page are reported context, not verification."},
   {name:"Omni Sector Board", src:"Notion: sovereign data node (omni_sector_board.html)",
    body:"Legacy sector board UI for the Sovereign Omni Node lineage. Modern line: omni_legacy117 (robust-Z, bounded AR2, exact ProfitOracle). PIN NOTE (pin-driven): codebase UNFOUND in Drive, packs, or bench as of 2026-12-30; entry held pin:probe-only, board not fabricated. Note clears when the file surfaces via Drive or chat."},
   {name:"April Desktop (restored 12/26)", src:"Notion: sovereign data node screenshots",
    body:"Restored April desktop layout + AI model structure screenshots (12/26); ledgers restored 2/27/26 per page note. The modern pair is the successor surface; the April layout is kept as a named sub-layer for parity reference."}
  ];

  /* Sov Globe modernized sub-layer: the legacy Hegemon Lens elements
     compiled onto the modern pair. Nodes = registry modules placed
     on the sphere; routes = GEP channel edges (routegraph, not a
     picture). Metrics map the legacy lens fields onto modern
     inference quantities. Data only; rendering in app.js. */
  w.JCGlobe = {
    nodes: [
      {id:"JuniorHome", slot:1, lat:38, lon:-40, trit:1},
      {id:"web3node", slot:13, lat:24, lon:30, trit:1},
      {id:"goldend", slot:28, lat:52, lon:110, trit:1},
      {id:"JuniorMemSys", slot:5, lat:-12, lon:-70, trit:0},
      {id:"JuniorOmega", slot:7, lat:8, lon:150, trit:0},
      {id:"JuniorStock", slot:10, lat:-30, lon:20, trit:1},
      {id:"JuniorQuant", slot:11, lat:-44, lon:80, trit:0},
      {id:"JuniorDrive", slot:17, lat:16, lon:-130, trit:1},
      {id:"JuniorFetch", slot:6, lat:60, lon:-110, trit:0},
      {id:"JuniorLand", slot:26, lat:-58, lon:-30, trit:1},
      {id:"JuniorSea", slot:27, lat:44, lon:-170, trit:1},
      {id:"AGI_SDK", slot:15, lat:-4, lon:170, trit:-1}
    ],
    routes: [[0,1],[1,2],[0,4],[4,5],[5,6],[0,7],[7,8],[0,9],[0,10],[4,11],[1,3],[3,7]],
    metrics: [
      {id:"g-count", label:"Nodes / routes", value:"12 / 12", note:"registry modules on sphere / GEP edges"},
      {id:"g-bayes", label:"Consensus (modern)", value:"ProfitOracle exact", note:"replaces legacy bayes field; omni_legacy117 consensus, no float posterior"},
      {id:"g-entropy", label:"Corpus entropy surface", value:"full@5 0.5209", note:"corpus5445 canonical retrieval; candidate6097 0.5148 not adopted"},
      {id:"g-phase", label:"Phase / gate", value:"gate -320 zero-FN", note:"parity_tanimoto120 window verified 48,000 checks, 0 violations"}
    ],
    phases: [
      ["EARLY_RECOVERY","#00ff88"],["BULL_MARKET","#00e600"],["MARKET_TOP","#ffd700"],
      ["EARLY_RECESSION","#ff9900"],["FULL_RECESSION","#ff3333"],["BEAR_MARKET","#ff0066"],
      ["LATE_BEAR","#9966ff"],["MARKET_BOTTOM","#3399ff"]],
    movers: {count: 320, seed: 119, note:"seeded LCG movers (deterministic stand-in for the live node feed; legacy V136 used unseeded Math.random + 1200 mock movers and polled localhost:8080/api/state every 5s - the modern layer reads loopback status with this seeded fallback, labelled)"},
    ticker: "RAIN etched146 photon8 passed7 .. GATE -320 .. SHARD LEDGER wikitext trainable=false (shard1 missing) .. STELLATION block-box base243 1.625bpw dense .. OMEGA job receipts close-chained .. LAND 484/513.16 SEA 561/427.94 .."
  };
  w.JCRails = { rails: RAILS, modules: MODULES, planes: PLANES, pinout: PINOUT,
    byPlane: function (p) { return MODULES.filter(function (m) { return !p || p === "all" || m.plane === p; }); },
    search: function (q) { q = (q || "").toLowerCase();
      return MODULES.filter(function (m) { return m.name.toLowerCase().indexOf(q) >= 0; }); } };
})(window);
