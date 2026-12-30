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
    var fl = $("admin-flags"); fl.innerHTML = "";
    window.JCModels.flags.forEach(function (f) {
      var row = document.createElement("p");
      var b = document.createElement("button"); b.className = "jc-btn";
      b.textContent = f + " = false"; b.disabled = true;
      b.title = "Hard flag: flips only via goldend Flagstaff receipt, never from this panel";
      row.appendChild(b); fl.appendChild(row); });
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
