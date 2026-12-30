/* JuniorHome modern pair — Shared Kernel: end-user options store.
   Layer: Infrastructure/Adapters (persistence) + Shared Kernel
   (tokens). No business logic. Persisted local-first, reset path,
   reactive via CustomEvent 'jc-options'. MIT, no telemetry. */
(function (w) {
  "use strict";
  var KEY = "jc-options-v1";
  var DEFAULTS = { theme: "system", accent: "periwinkle", contrast: "normal",
    density: "comfortable", motion: "full", fontScale: 1.0 };
  function load() {
    try { var raw = localStorage.getItem(KEY); if (!raw) return Object.assign({}, DEFAULTS);
      var p = JSON.parse(raw); return Object.assign({}, DEFAULTS, p); }
    catch (e) { return Object.assign({}, DEFAULTS); }
  }
  var state = load();
  function apply() {
    var r = document.documentElement;
    var dark = state.theme === "dark" || (state.theme === "system" &&
      w.matchMedia && w.matchMedia("(prefers-color-scheme: dark)").matches);
    r.setAttribute("data-theme", dark ? "dark" : "light");
    r.setAttribute("data-accent", state.accent);
    r.setAttribute("data-contrast", state.contrast);
    r.setAttribute("data-density", state.density);
    r.setAttribute("data-motion", state.motion);
    r.style.fontSize = (16 * state.fontScale) + "px";
    try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {}
    w.dispatchEvent(new CustomEvent("jc-options", { detail: Object.assign({}, state) }));
  }
  w.JCOptions = {
    get: function () { return Object.assign({}, state); },
    set: function (patch) { state = Object.assign({}, state, patch); apply(); },
    reset: function () { state = Object.assign({}, DEFAULTS); apply(); },
    defaults: Object.assign({}, DEFAULTS), apply: apply
  };
  document.addEventListener("DOMContentLoaded", apply);
})(window);
