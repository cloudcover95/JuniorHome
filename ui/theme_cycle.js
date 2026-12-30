/* JuniorHome theme cycle — SPDX-License-Identifier: MIT
   The dashboard's reskins are THEMES, not filters.
   Stonefield is one reskin among peers (it is also a
   module; its dashboard toggle lives in the mode bar,
   not here). This script owns only colorways:
     main (default) -> stonefield -> periwinkle_array
     -> maroon_roue -> golden -> mce_gaia_flip
     -> mce_sea_flip -> mce_stars_flip -> main ...
   MCE flips take an existing MCE colorway and make it
   the main palette. One button cycles; the choice
   persists locally (localStorage, this machine only,
   no telemetry). Zero CDN, works offline. */
(function () {
  var VARS = ["--bg","--panel","--line","--ink","--mut","--neg","--pos","--accent","--ok"];
  var THEMES = {
    main: { label: "Main", vars: null },
    stonefield: { label: "Stonefield", vars: {
      "--bg":"#0c0d09","--panel":"#14150f","--line":"#33351f","--ink":"#e9e7d8",
      "--mut":"#a3a586","--neg":"#e07a4a","--pos":"#9db38a","--accent":"#4a4d2a","--ok":"#a8c686" } },
    periwinkle_array: { label: "Periwinkle Array", vars: {
      "--bg":"#0a0a18","--panel":"#12122a","--line":"#2e2e5c","--ink":"#e3e3ff",
      "--mut":"#9d9dc9","--neg":"#f0a35e","--pos":"#ccccff","--accent":"#3d3d8f","--ok":"#8fe3c0" } },
    maroon_roue: { label: "Maroon Roue", vars: {
      "--bg":"#12060b","--panel":"#1d0a12","--line":"#4a1626","--ink":"#f3e2e6",
      "--mut":"#b98a97","--neg":"#ff5a4a","--pos":"#f0c35c","--accent":"#7a1f3d","--ok":"#9fd48a" } },
    golden: { label: "Golden", vars: {
      "--bg":"#0b0903","--panel":"#171204","--line":"#4a3a10","--ink":"#f7ecc8",
      "--mut":"#bfa75e","--neg":"#e07a4a","--pos":"#ffe9a8","--accent":"#6b5518","--ok":"#b7d47f" } },
    mce_gaia_flip: { label: "MCE Gaia Flip", vars: {
      "--bg":"#070d08","--panel":"#0e1a10","--line":"#274a2e","--ink":"#e4f2e2",
      "--mut":"#93b894","--neg":"#e07a4a","--pos":"#a8e063","--accent":"#1f4d2a","--ok":"#7fc97f" } },
    mce_sea_flip: { label: "MCE Sea Flip", vars: {
      "--bg":"#0d0716","--panel":"#170b2a","--line":"#3a2060","--ink":"#efe8ff",
      "--mut":"#b78cff","--neg":"#ff9a5c","--pos":"#4fe3d0","--accent":"#341a5e","--ok":"#7fe3c9" } },
    mce_stars_flip: { label: "MCE Stars Flip", vars: {
      "--bg":"#05070f","--panel":"#0a0f22","--line":"#22335e","--ink":"#e8efff",
      "--mut":"#8fa8d8","--neg":"#f0a35e","--pos":"#7ae0ff","--accent":"#16295c","--ok":"#8fe3b0" } }
  };
  var ORDER = Object.keys(THEMES);
  function apply(name) {
    var root = document.documentElement;
    VARS.forEach(function (v) { root.style.removeProperty(v); });
    var t = THEMES[name];
    if (t && t.vars) VARS.forEach(function (v) {
      if (t.vars[v]) root.style.setProperty(v, t.vars[v]);
    });
    root.setAttribute("data-theme", name);
    try { localStorage.setItem("jh_theme", name); } catch (e) {}
    var b = document.getElementById("jhThemeBtn");
    if (b) b.textContent = "Theme: " + (t ? t.label : name);
  }
  function cycle() {
    var cur = document.documentElement.getAttribute("data-theme") || "main";
    apply(ORDER[(ORDER.indexOf(cur) + 1) % ORDER.length]);
  }
  function init() {
    var saved = "main";
    try { saved = localStorage.getItem("jh_theme") || "main"; } catch (e) {}
    if (!THEMES[saved]) saved = "main";
    var b = document.createElement("button");
    b.id = "jhThemeBtn"; b.type = "button";
    b.style.cssText = "position:fixed;right:10px;bottom:10px;z-index:99";
    b.addEventListener("click", cycle);
    document.body.appendChild(b);
    apply(saved);
  }
  if (document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", init); else init();
})();
