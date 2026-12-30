/* JuniorHome mesh viewport — SPDX-License-Identifier: MIT
   The mesh-integrity persistent viewport is the main window
   viewport for every module. Swapping the main frame to
   a module drops the mesh to a picture-in-picture in the
   frame's corner, still rendering integrity. Selection
   is by end user (buttons) or by model prompt injection
   (a local deterministic keyword router over the prompt
   text — no network, no model pull). Zero CDN, offline:
   if /api/mesh/svd is unreachable, a JS mirror of the
   golden-spiral mesh renders and is labelled as such. */
(function () {
  var mesh = null;
  var VIEWS = {
    mesh: { label: "Mesh Integrity", keys: ["mesh", "integrity", "manifold"] },
    landsea: { label: "Land vs Sea", keys: ["land", "sea", "touring", "seacraft"], api: "/api/landsea/status" },
    engines: { label: "14-Rail Engines", keys: ["engine", "rails"], api: "/api/engines/status" },
    ledgers: { label: "Ledger Pool", keys: ["ledger", "pool", "collect"], api: "/api/ledgers/status" },
    sceneforge: { label: "SceneForge Generator", keys: ["scene", "forge", "generate", "blender"], api: "/api/sceneforge/status" }
  };
  function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
  function draw(cv, m) {
    if (!cv || !m) return;
    var ctx = cv.getContext("2d"), W = cv.width, H = cv.height;
    ctx.clearRect(0, 0, W, H);
    var pos = cssVar("--pos") || "#7ab8e0", neg = cssVar("--neg") || "#e07a4a",
        mut = cssVar("--mut") || "#9a9a94", line = cssVar("--line") || "#2a2a2e";
    function px(n) { return [(n.x + 1) / 2 * (W - 16) + 8, (n.y + 1) / 2 * (H - 16) + 8]; }
    ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath();
    (m.edges || []).forEach(function (e) {
      var a = m.nodes[e[0]], b = m.nodes[e[1]]; if (!a || !b) return;
      var pa = px(a), pb = px(b); ctx.moveTo(pa[0], pa[1]); ctx.lineTo(pb[0], pb[1]);
    });
    ctx.stroke();
    (m.nodes || []).forEach(function (n) {
      var p = px(n); ctx.fillStyle = n.trit > 0 ? pos : (n.trit < 0 ? neg : mut);
      ctx.beginPath(); ctx.arc(p[0], p[1], cv.id === "vpPip" ? 1.6 : 3, 0, 6.2832); ctx.fill();
    });
  }
  function mirrorMesh() { /* JS mirror of omni_svd_tda.mesh_snapshot node field */
    var phi = (1 + Math.sqrt(5)) / 2, nodes = [], flat = [], i, t, th, az, sh;
    for (i = 0; i < 48; i++) {
      t = (i + 0.5) / 48; th = Math.acos(1 - 2 * t); az = 2 * Math.PI * i / phi + (20261224 % 97) * 0.01;
      sh = 0.52 + 0.48 * (0.5 + 0.5 * Math.sin(i * 0.73));
      var x = sh * Math.sin(th) * Math.cos(az), y = sh * Math.sin(th) * Math.sin(az), z = sh * Math.cos(th);
      nodes.push({ id: i, x: x, y: y, z: z, trit: 0 }); flat.push(x * 0.6 + y * 0.3 + z * 0.1);
    }
    var sorted = flat.map(Math.abs).sort(function (a, b) { return a - b; });
    var cap = sorted[Math.floor((flat.length - 1) * 0.95)];
    var capped = flat.map(function (v) { return Math.min(Math.abs(v), cap); });
    var scale = capped.reduce(function (a, b) { return a + b; }, 0) / flat.length;
    nodes.forEach(function (n, j) { n.trit = flat[j] > 0.5 * scale ? 1 : (flat[j] < -0.5 * scale ? -1 : 0); });
    var edges = []; for (i = 0; i < 48; i++) { edges.push([i, (i + 5) % 48]); edges.push([i, (i + 3) % 48]); }
    return { nodes: nodes, edges: edges, n_nodes: 48, n_edges: edges.length,
             svd: { executed: false }, i2s_hex: "(offline mirror)", mirror: true };
  }
  function meta(m, src) {
    var el = document.getElementById("vpMeta"); if (!el || !m) return;
    el.textContent = "mesh integrity · nodes=" + (m.n_nodes || (m.nodes || []).length) +
      " edges=" + (m.n_edges || (m.edges || []).length) +
      " betti=" + JSON.stringify(m.betti || {}) +
      " integrity=trit-fieldcore" +
      " i2s=" + String(m.i2s_hex || "").slice(0, 24) + " · " + src;
  }
  function render(src) {
    draw(document.getElementById("vpMesh"), mesh);
    draw(document.getElementById("vpPip"), mesh);
    meta(mesh, src);
  }
  function select(name, html) {
    var main = document.getElementById("vpMesh"), pip = document.getElementById("vpPip"),
        mod = document.getElementById("vpModule"), lab = document.getElementById("vpMode");
    if (!main || !mod) return;
    var pipOff = false; try { pipOff = localStorage.getItem("jh_pip") === "off"; } catch (e) {}
    if (name === "mesh" && !html) {
      main.hidden = false; mod.hidden = true; pip.hidden = true;
      if (lab) lab.textContent = "mesh";
    } else {
      main.hidden = true; mod.hidden = false; pip.hidden = pipOff;
      if (lab) lab.textContent = (VIEWS[name] || {}).label || name;
      if (html) { mod.innerHTML = html; }
      else if (VIEWS[name] && VIEWS[name].api) {
        mod.innerHTML = "<pre>loading…</pre>";
        fetch(VIEWS[name].api).then(function (r) { return r.json(); }).then(function (d) {
          mod.innerHTML = "<pre>" + JSON.stringify(d, null, 2).slice(0, 4000) + "</pre>";
        }).catch(function (e) { mod.innerHTML = "<pre>offline: " + e.message + "</pre>"; });
      }
    }
    render("live");
  }
  function routePrompt(text) {
    var s = " " + String(text || "").toLowerCase() + " ", best = "mesh", hit = false;
    Object.keys(VIEWS).forEach(function (k) {
      VIEWS[k].keys.forEach(function (w) { if (s.indexOf(w) >= 0) { best = k; hit = true; } });
    });
    select(best);
    return hit ? best : "mesh (no module matched)";
  }
  function init() {
    var bar = document.getElementById("vpBar");
    if (bar) {
      Object.keys(VIEWS).forEach(function (k) {
        var b = document.createElement("button"); b.type = "button"; b.className = "ghost";
        b.textContent = VIEWS[k].label;
        b.addEventListener("click", function () { select(k); });
        bar.appendChild(b);
      });
      var inp = document.createElement("input"); inp.id = "vpPrompt"; inp.size = 28;
      inp.placeholder = "prompt injection: show sea / open ledgers…";
      var go = document.createElement("button"); go.type = "button"; go.textContent = "Inject";
      go.addEventListener("click", function () { routePrompt(inp.value); });
      bar.appendChild(inp); bar.appendChild(go);
    }
    fetch("/api/mesh/svd").then(function (r) { return r.json(); }).then(function (d) {
      mesh = d.mesh || d; render("live · /api/mesh/svd");
    }).catch(function () { mesh = mirrorMesh(); render("offline JS mirror (labelled)"); });
  }
  window.JHViewport = { select: select, routePrompt: routePrompt,
    showHTML: function (name, html) { select(name, html); } };
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", init); else init();
})();
