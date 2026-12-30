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
  }
  var COMMANDS = [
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
    });
    sync();
  });
})();
