/* JuniorHome modern pair — Interaction Layer: tabs, sub-index,
   module cards, command palette + keyboard hooks. Controllers only;
   domain data lives in rails.js, persistence in options.js. */
(function () {
  "use strict";
  var state = { tab: "modules", plane: "all", query: "" };
  function $(id) { return document.getElementById(id); }
  function renderModules() {
    var list = window.JCRails.search(state.query);
    list = list.filter(function (m) { return state.plane === "all" || m.plane === state.plane; });
    var grid = $("modules-grid"); grid.innerHTML = "";
    list.forEach(function (m) {
      var card = document.createElement("article"); card.className = "card";
      card.setAttribute("role", "listitem");
      var h = document.createElement("h3"); h.textContent = m.name; card.appendChild(h);
      var meta = document.createElement("p");
      meta.textContent = "slot " + m.slot + " · plane " + m.plane + " · pin:" + m.pin;
      card.appendChild(meta);
      var st = document.createElement("p"); st.className = "st";
      st.textContent = "fallback: compiled pack118 state"; card.appendChild(st);
      var btn = document.createElement("button"); btn.className = "jc-btn";
      btn.textContent = "Refresh status";
      btn.addEventListener("click", function () { refresh(card, m, st); });
      card.appendChild(btn); grid.appendChild(card);
    });
    $("modcount").textContent = list.length + " / 28 modules";
  }
  function refresh(card, m, st) {
    if (location.protocol.indexOf("http") !== 0) { st.textContent = "fallback: file mode (no server)"; return; }
    fetch("/api/" + m.name.toLowerCase() + "/status").then(function (r) {
      return r.ok ? r.json() : null; }).then(function (j) {
      st.textContent = j ? "live: " + JSON.stringify(j).slice(0, 90) : "fallback: no endpoint";
    }).catch(function () { st.textContent = "fallback: endpoint unreachable"; });
  }
  function renderRails() {
    var host = $("rails-grid"); host.innerHTML = "";
    window.JCRails.rails.forEach(function (rail) {
      var sec = document.createElement("section"); sec.className = "card";
      var h = document.createElement("h3"); h.textContent = "JuniorMCE · " + rail.name;
      sec.appendChild(h);
      var ul = document.createElement("ul");
      rail.items.forEach(function (it) { var li = document.createElement("li");
        li.textContent = it; ul.appendChild(li); });
      sec.appendChild(ul); host.appendChild(sec);
    });
  }
  function renderDeck(sub) {
    var host = $("deckhost"); host.innerHTML = "";
    document.querySelectorAll("[data-sub]").forEach(function (b) {
      b.setAttribute("aria-selected", String(b.getAttribute("data-sub") === sub)); });
    if (sub === "capability" || sub === "geode") {
      var img = document.createElement("img");
      img.src = sub === "capability" ? "assets/deck_capability.svg" : "assets/geode_schematic.svg";
      img.alt = sub === "capability" ? "JuniorDeck capability schematic" : "JuniorDeck Geode RP2040 pinout schematic";
      img.style.width = "100%"; host.appendChild(img);
      var note = document.createElement("p");
      note.textContent = "Schematic as landed (Drive dev-content + chat upload 2026-12-30). Not flashed: trit_mcu=false, live=false.";
      host.appendChild(note); return;
    }
    var pin = window.JCRails.pinout;
    var sec = document.createElement("section"); sec.className = "card";
    var h = document.createElement("h3"); h.textContent = "Geode pin core — " + pin.mcu; sec.appendChild(h);
    var ul = document.createElement("ul");
    [pin.rows, pin.cols, pin.padRows, pin.padCols, pin.display, pin.mux, pin.osai]
      .forEach(function (t) { var li = document.createElement("li"); li.textContent = t; ul.appendChild(li); });
    pin.adc.forEach(function (a) { var li = document.createElement("li");
      li.textContent = "ADC " + a[0] + " — " + a[1] + " knob"; ul.appendChild(li); });
    var fl = document.createElement("li");
    fl.textContent = "flags: " + Object.keys(pin.flags).map(function (k) {
      return k + "=" + pin.flags[k]; }).join(" ");
    ul.appendChild(fl);
    var pk = document.createElement("li");
    pk.textContent = "package: " + pin.package.join(" · ") + " (synced=false)";
    ul.appendChild(pk);
    sec.appendChild(ul); host.appendChild(sec);
  }
  function renderModels() {
    var host = $("models-grid"); host.innerHTML = "";
    window.JCModels.models.forEach(function (m) {
      var card = document.createElement("article"); card.className = "card";
      var h = document.createElement("h3"); h.textContent = m.name; card.appendChild(h);
      [["kind", m.kind], ["source", m.source], ["spec", m.spec],
       ["footprint", m.footprint], ["latency", m.latency],
       ["status", m.status]].forEach(function (kv) {
        var p = document.createElement("p");
        p.textContent = kv[0] + ": " + kv[1]; card.appendChild(p); });
      host.appendChild(card);
    });
    var inj = $("injections"); inj.innerHTML = "";
    window.JCModels.injections.forEach(function (t) {
      var li = document.createElement("li"); li.textContent = t; inj.appendChild(li); });
    var st = $("streams"); st.innerHTML = "";
    window.JCModels.streams.forEach(function (r) {
      var li = document.createElement("li");
      li.textContent = r.name + " — " + r.state; st.appendChild(li); });
    var ov = $("overlay-panel"); ov.innerHTML = "";
    var O = window.JCModels.overlay;
    [["state", O.state], ["slot", O.slot],
     ["placement", O.placement], ["portal", O.portal],
     ["mount via", O.mount_via]].forEach(function (kv) {
      var p = document.createElement("p");
      p.textContent = kv[0] + ": " + kv[1]; ov.appendChild(p); });
    var vt = document.createElement("p");
    vt.textContent = "mount votes (Flagstaff 6-vote AND, all required):";
    ov.appendChild(vt);
    O.mount_votes.forEach(function (v) {
      var row = document.createElement("p");
      var b = document.createElement("button"); b.className = "jc-btn";
      b.textContent = v; b.disabled = true;
      b.title = "Admin mount executes in the local JuniorHome runtime (goldend overlay121), never from this static panel";
      row.appendChild(b); ov.appendChild(row); });
    var mt = document.createElement("p");
    mt.textContent = "MCP tools: " + O.mcp_tools.join(", ") +
      " — write tools: none";
    ov.appendChild(mt);
    var fl = $("admin-flags"); fl.innerHTML = "";
    window.JCModels.flags.forEach(function (f) {
      var row = document.createElement("p");
      var b = document.createElement("button"); b.className = "jc-btn";
      b.textContent = f + " = false"; b.disabled = true;
      b.title = "Hard flag: flips only via goldend Flagstaff receipt, never from this panel";
      row.appendChild(b); fl.appendChild(row); });
  }
  var globeRAF = null, globeLock = null;
  var editorCells = null, editorEdits = 0;
  function editorSeed() {
    var cells = new Array(96).fill(null);
    window.JCGlobe.nodes.forEach(function (n) {
      var cx = Math.min(11, Math.max(0, Math.floor((n.lon + 180) / 360 * 12)));
      var cy = Math.min(7, Math.max(0, Math.floor((n.lat + 60) / 120 * 8)));
      var i = cy * 12 + cx;
      cells[i] = cells[i] === null ? n.trit : (cells[i] + n.trit) / 2; });
    return cells; }
  function juniorAbsmeanJS(values) {
    var sorted = values.slice().sort(function (a, b) { return Math.abs(a) - Math.abs(b); });
    var p95 = sorted[Math.min(sorted.length - 1, Math.floor(0.95 * sorted.length))];
    var cap = Math.abs(p95);
    var clipped = values.map(function (v) { return Math.max(-cap, Math.min(cap, v)); });
    var scale = clipped.reduce(function (a, v) { return a + Math.abs(v); }, 0) / clipped.length;
    var trits = clipped.map(function (v) { return scale === 0 ? 0 : (v > 0.5 * scale ? 1 : (v < -0.5 * scale ? -1 : 0)); });
    return {scale: scale, trits: trits, active: trits.filter(function (t) { return t !== 0; }).length}; }
  function renderEditor() {
    var g = document.getElementById("editorGrid"); if (!g) return;
    if (editorCells === null) editorCells = editorSeed();
    g.innerHTML = "";
    editorCells.forEach(function (c, i) {
      var b = document.createElement("button");
      b.textContent = c === null ? "." : (c > 0 ? "+1" : (c < 0 ? "-1" : "0"));
      b.style.background = c === null ? "#27272a" : (c > 0 ? "#ffd700" : (c < 0 ? "#f87171" : "#a1a1aa"));
      b.style.color = "#111"; b.style.fontSize = "10px"; b.style.padding = "4px 0";
      b.addEventListener("click", function () {
        editorCells[i] = c === null ? 1 : (c === 1 ? 0 : (c === 0 ? -1 : null));
        editorEdits++; renderEditor(); });
      g.appendChild(b); });
    document.getElementById("editorApply").onclick = function () {
      var covered = editorCells.filter(function (c) { return c !== null; });
      var coverage = covered.length / 96;
      var filled = editorCells.map(function (c) { return c === null ? 0 : c; });
      var mean = filled.reduce(function (a, v) { return a + v; }, 0) / 96;
      var res = juniorAbsmeanJS(filled.map(function (v) { return v - mean; }));
      var lod = res.active > 48 ? 1 : (res.active > 0 ? 0 : -1);
      var dims = lod === 1 ? "24x16 (384)" : (lod === 0 ? "12x8 (96)" : "6x4 (24)");
      var gate = coverage >= 0.5 && res.active > 0;
      document.getElementById("editorOut").innerHTML =
        "<p>coverage " + coverage.toFixed(4) + " .. active " + res.active +
        " .. scale " + res.scale.toFixed(4) + "<br>LOD trit " + lod + " .. mesh " + dims +
        "<br>scene gate: <strong>" + (gate ? "ACCEPT" : "REJECT") + "</strong>" +
        " .. edits " + editorEdits + " (sandbox)</p>"; };
    document.getElementById("editorReset").onclick = function () {
      editorCells = editorSeed(); editorEdits = 0; renderEditor();
      document.getElementById("editorOut").innerHTML = '<p class="dim">Reset to node seed.</p>'; }; }
  function globeSettings() {
    try { return Object.assign({routes:true, movers:true, rotate:true, labels:true},
      JSON.parse(localStorage.getItem("jc-globe-v1") || "{}")); }
    catch (e) { return {routes:true, movers:true, rotate:true, labels:true}; } }
  function seededMovers(G) {
    var seed = G.movers.seed >>> 0;
    function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
    var out = [];
    for (var i = 0; i < G.movers.count; i++) {
      var ph = G.phases[Math.floor(rnd() * G.phases.length)];
      out.push({phase: ph[0], color: ph[1], bayes: rnd(), z: rnd() * 50,
        x: (rnd() - 0.5) * 40, y: (rnd() - 0.5) * 40,
        la: (rnd() - 0.5) * 2.4, lo: rnd() * 6.2832,
        stance: rnd() > 0.8 ? "STRATEGIC_ACCUMULATE" : "HOLD"}); }
    return out; }
  function renderGlobe() {
    var G = window.JCGlobe; if (!G) return;
    var st = globeSettings();
    ["routes","movers","rotate","labels"].forEach(function (k) {
      var el = document.getElementById("ga-" + k);
      if (el) { el.checked = !!st[k]; el.addEventListener("change", function () {
        st[k] = el.checked; localStorage.setItem("jc-globe-v1", JSON.stringify(st)); renderGlobe(); }); } });
    var movers = seededMovers(G);
    var avgB = movers.reduce(function (a, m) { return a + m.bayes; }, 0) / movers.length;
    var avgZ = movers.reduce(function (a, m) { return a + m.z; }, 0) / movers.length;
    var counts = {}; movers.forEach(function (m) { counts[m.phase] = (counts[m.phase] || 0) + 1; });
    var dom = Object.keys(counts).reduce(function (a, b) { return counts[a] > counts[b] ? a : b; });
    document.getElementById("globeMetrics").innerHTML =
      '<p><strong>ACTIVE MOVERS:</strong> ' + movers.length + ' (seeded fallback)</p>' +
      '<p><strong>AVG BAYESIAN PULL:</strong> ' + avgB.toFixed(4) + '</p>' +
      '<p><strong>AVG ENTROPY (Z):</strong> ' + avgZ.toFixed(4) + '</p>' +
      '<p><strong>DOMINANT PHASE:</strong> ' + dom + '</p>' +
      G.metrics.map(function (m) { return '<p><strong>' + m.label + ':</strong> ' + m.value +
        '<br><span class="dim">' + m.note + '</span></p>'; }).join("");
    document.getElementById("globePhases").innerHTML = G.phases.map(function (p) {
      return '<p><span style="display:inline-block;width:12px;height:12px;background:' + p[1] +
        ';border-radius:3px"></span> ' + p[0] + ' (' + (counts[p[0]] || 0) + ')</p>'; }).join("");
    document.getElementById("globeTicker").textContent = "TICKER  " + G.ticker;
    var tl = document.getElementById("globeTargets"); tl.innerHTML = "";
    G.nodes.forEach(function (n, i) {
      var b = document.createElement("button"); b.textContent = n.id + " (slot " + n.slot + ")";
      b.addEventListener("click", function () { globeLock = (globeLock === i ? null : i);
        document.getElementById("globeLock").textContent = globeLock === null ?
          "Target lock: click a target to pin the inspector." : "Target Locked: " + n.id + " (click again to release)";
        document.getElementById("globeInspector").innerHTML =
          "<p><strong>" + n.id + "</strong></p><p>slot " + n.slot + " .. lat " + n.lat +
          " lon " + n.lon + "<br>trit state " + n.trit + " (+1 live route, 0 standby, -1 held)</p>" +
          "<p class=dim>Routegraph node; routes are GEP channel edges, gated by goldend receipts.</p>";
        document.getElementById("globeGradient").style.background =
          "linear-gradient(90deg, rgba(20,24,34,0), " + (n.trit > 0 ? "#ffd700" : n.trit < 0 ? "#f87171" : "#a1a1aa") + ")"; });
      tl.appendChild(b); tl.appendChild(document.createElement("br")); });
    var cv = document.getElementById("globeCanvas"); if (!cv) return;
    var ctx = cv.getContext("2d"); var W = cv.width, H = cv.height, R = 150;
    if (globeRAF) cancelAnimationFrame(globeRAF);
    var t0 = Date.now();
    (function tick() {
      if (document.getElementById("globe").hidden) { globeRAF = null; return; }
      var t = (Date.now() - t0) / 1000, rot = st.rotate ? t * 0.25 : 0;
      ctx.clearRect(0, 0, W, H); ctx.strokeStyle = "#3f3f46";
      ctx.beginPath(); ctx.arc(W/2, H/2, R, 0, 6.2832); ctx.stroke();
      ctx.fillStyle = "#ffea00"; ctx.beginPath(); ctx.arc(W/2, H/2, 4, 0, 6.2832); ctx.fill();
      function proj(la, lo) { var L = lo + rot;
        return [W/2 + R * Math.cos(la) * Math.sin(L), H/2 - R * Math.sin(la), Math.cos(la) * Math.cos(L)]; }
      if (st.movers) movers.forEach(function (m) { var p = proj(m.la, m.lo); if (p[2] < 0) return;
        ctx.fillStyle = m.color; ctx.fillRect(p[0] - 1.5, p[1] - 1.5, 3, 3); });
      var P = G.nodes.map(function (n) { return proj(n.lat * Math.PI/180, n.lon * Math.PI/180); });
      if (st.routes) { ctx.strokeStyle = "#52525b";
        G.routes.forEach(function (e) { var a2 = P[e[0]], b2 = P[e[1]];
          if (a2[2] > -0.2 && b2[2] > -0.2) { ctx.beginPath(); ctx.moveTo(a2[0], a2[1]); ctx.lineTo(b2[0], b2[1]); ctx.stroke(); } }); }
      G.nodes.forEach(function (n, i) { var p = P[i]; if (p[2] < -0.2) return;
        ctx.fillStyle = n.trit > 0 ? "#ffd700" : (n.trit < 0 ? "#f87171" : "#a1a1aa");
        ctx.beginPath(); ctx.arc(p[0], p[1], 4, 0, 6.2832); ctx.fill();
        if (st.labels) { ctx.fillStyle = "#e4e4e7"; ctx.font = "10px sans-serif"; ctx.fillText(n.id, p[0] + 6, p[1] - 4); } });
      globeRAF = requestAnimationFrame(tick); })();
  }
  function renderLegacy() {
    var g = document.getElementById("legacyGrid"); if (!g) return;
    g.innerHTML = "";
    window.JCLegacy.forEach(function (l) {
      var c = document.createElement("article"); c.className = "card";
      var h3 = document.createElement("h3"); h3.textContent = l.name;
      var p1 = document.createElement("p"); p1.className = "dim"; p1.textContent = l.src;
      var p2 = document.createElement("p"); p2.textContent = l.body;
      c.appendChild(h3); c.appendChild(p1); c.appendChild(p2); g.appendChild(c); });
  }
  function renderLinks() {
    var mcp = $("mcp-list"); mcp.innerHTML = "";
    window.JCLinks.mcp.forEach(function (m) {
      var li = document.createElement("li");
      li.textContent = m.name + " — " + m.scope + " · " + m.state; mcp.appendChild(li); });
    var lk = $("link-list"); lk.innerHTML = "";
    var saved = {};
    try { saved = JSON.parse(localStorage.getItem("jc-links-v1") || "{}"); } catch (e) {}
    window.JCLinks.links.forEach(function (L, i) {
      var row = document.createElement("p");
      var b = document.createElement("button"); b.className = "jc-btn";
      var on = saved[i] !== false;
      b.textContent = (on ? "linked " : "unlinked ") + L.from + " -> " + L.to;
      b.setAttribute("aria-pressed", String(on));
      b.addEventListener("click", function () {
        saved[i] = !(saved[i] !== false);
        localStorage.setItem("jc-links-v1", JSON.stringify(saved)); renderLinks(); });
      row.appendChild(b);
      var span = document.createElement("span");
      span.textContent = " via " + L.via; row.appendChild(span); lk.appendChild(row); });
    var bs = $("base-list"); if (bs) { bs.innerHTML = "";
      window.JCLinks.bases.forEach(function (B) {
        var li = document.createElement("li");
        li.textContent = B.name + " - " + B.kind + " - " + B.note; bs.appendChild(li); }); }
    var pu = $("purity-list"); if (pu) { pu.innerHTML = "";
      window.JCLinks.purity.forEach(function (P) {
        var li = document.createElement("li");
        li.textContent = P.rule + " - " + P.state; pu.appendChild(li); }); }
    var pp = $("pipe-list"); if (pp) { pp.innerHTML = "";
      window.JCLinks.pipes.forEach(function (P) {
        var li = document.createElement("li");
        li.textContent = P.pipe + " - " + P.state; pp.appendChild(li); }); }
    var pt = $("port-list"); pt.innerHTML = "";
    window.JCLinks.ports.forEach(function (P) {
      var card = document.createElement("article"); card.className = "card";
      var h = document.createElement("h3"); h.textContent = P.name; card.appendChild(h);
      [["bits", P.bits], ["use", P.use], ["rule", P.rule]].forEach(function (kv) {
        var pp = document.createElement("p"); pp.textContent = kv[0] + ": " + kv[1];
        card.appendChild(pp); });
      pt.appendChild(card); });
  }
  function renderIndex() {
    var host = $("subindex"); host.innerHTML = "";
    var letters = {};
    window.JCRails.modules.forEach(function (m) {
      var L = m.name.charAt(0).toUpperCase(); (letters[L] = letters[L] || []).push(m); });
    Object.keys(letters).sort().forEach(function (L) {
      var row = document.createElement("p");
      var strong = document.createElement("strong"); strong.textContent = L + ": ";
      row.appendChild(strong);
      letters[L].forEach(function (m, i) {
        var a = document.createElement("a"); a.href = "#"; a.textContent = m.name;
        a.addEventListener("click", function (ev) { ev.preventDefault();
          state.query = m.name; state.tab = "modules"; sync(); });
        row.appendChild(a);
        if (i < letters[L].length - 1) row.appendChild(document.createTextNode(" · "));
      });
      host.appendChild(row);
    });
  }
  function sync() {
    document.querySelectorAll("[data-tab]").forEach(function (b) {
      var on = b.getAttribute("data-tab") === state.tab;
      b.setAttribute("aria-selected", String(on));
      document.getElementById(b.getAttribute("data-tab")).hidden = !on; });
    if (state.tab === "modules") renderModules();
    if (state.tab === "rails") renderRails();
    if (state.tab === "index") renderIndex();
    if (state.tab === "deck") renderDeck(state.sub || "capability");
    if (state.tab === "models") renderModels();
    if (state.tab === "links") renderLinks();
    if (state.tab === "sovereign") renderLegacy();
    if (state.tab === "globe") { renderGlobe(); renderEditor(); }
  }
  var COMMANDS = [
    { name: "Go: Local Models tab", run: function () { state.tab = "models"; sync(); } },
    { name: "Go: MCP / Linking / Ports tab", run: function () { state.tab = "links"; sync(); } },    { name: "Go: Deck tab — capability schematic", run: function () { state.tab = "deck"; state.sub = "capability"; sync(); } },
    { name: "Go: Deck tab — Geode pinout", run: function () { state.tab = "deck"; state.sub = "geode"; sync(); } },
    { name: "Go: Deck tab — pin core", run: function () { state.tab = "deck"; state.sub = "pincore"; sync(); } },
    { name: "Go: Modules tab", run: function () { state.tab = "modules"; sync(); } },
    { name: "Go: JuniorMCE Rails tab", run: function () { state.tab = "rails"; sync(); } },
    { name: "Go: Sub-index tab", run: function () { state.tab = "index"; sync(); } },
    { name: "Go: Architecture page", run: function () { location.href = "architecture.html"; } },
    { name: "Theme: dark", run: function () { window.JCOptions.set({ theme: "dark" }); } },
    { name: "Theme: light", run: function () { window.JCOptions.set({ theme: "light" }); } },
    { name: "Theme: system", run: function () { window.JCOptions.set({ theme: "system" }); } },
    { name: "Density: compact", run: function () { window.JCOptions.set({ density: "compact" }); } },
    { name: "Density: comfortable", run: function () { window.JCOptions.set({ density: "comfortable" }); } },
    { name: "Motion: reduced", run: function () { window.JCOptions.set({ motion: "reduced" }); } },
    { name: "Reset options", run: function () { window.JCOptions.reset(); location.reload(); } }
  ];
  function palette() {
    var host = $("palette"); var open = host.classList.toggle("open");
    if (!open) return;
    var input = $("palette-input"); input.value = ""; drawPalette(""); input.focus();
  }
  function drawPalette(q) {
    var list = $("palette-list"); list.innerHTML = "";
    COMMANDS.filter(function (c) { return c.name.toLowerCase().indexOf(q.toLowerCase()) >= 0; })
      .forEach(function (c) { var b = document.createElement("button");
        b.className = "jc-btn jc-cmd"; b.textContent = c.name;
        b.addEventListener("click", function () { $("palette").classList.remove("open"); c.run(); });
        list.appendChild(b); });
  }
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("[data-tab]").forEach(function (b) {
      b.addEventListener("click", function () { state.tab = b.getAttribute("data-tab"); sync(); }); });
    document.querySelectorAll("[data-sub]").forEach(function (b) {
      b.addEventListener("click", function () { state.sub = b.getAttribute("data-sub"); renderDeck(state.sub); }); });
    $("plane").addEventListener("change", function () { state.plane = this.value; renderModules(); });
    $("q").addEventListener("input", function () { state.query = this.value; renderModules(); });
    $("palette-input").addEventListener("input", function () { drawPalette(this.value); });
    $("cmdk").addEventListener("click", palette);
    document.addEventListener("keydown", function (ev) {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") { ev.preventDefault(); palette(); }
      if (ev.key === "Escape") $("palette").classList.remove("open");
      if (ev.key === "1" && ev.altKey) { state.tab = "modules"; sync(); }
      if (ev.key === "2" && ev.altKey) { state.tab = "rails"; sync(); }
      if (ev.key === "3" && ev.altKey) { state.tab = "index"; sync(); }
      if (ev.key === "4" && ev.altKey) { state.tab = "deck"; sync(); }
      if (ev.key === "5" && ev.altKey) { state.tab = "models"; sync(); }
      if (ev.key === "6" && ev.altKey) { state.tab = "links"; sync(); }
    });
    var sealBtn = $("admin-seal");
    if (sealBtn) sealBtn.addEventListener("click", function () {
      $("seal-out").textContent =
        "pack118 close ea9f9de22b70a1f6 · Drive verified guard v4 · pack119 staged";
    });
    sync();
  });
})();
