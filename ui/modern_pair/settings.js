/* JuniorHome modern pair — Interaction Layer: settings panel UI.
   Surfaces every JCOptions field; no domain logic. */
(function () {
  "use strict";
  function el(tag, cls, text) { var e = document.createElement(tag);
    if (cls) e.className = cls; if (text) e.textContent = text; return e; }
  function field(label, key, values) {
    var wrap = el("label", "jc-field"); wrap.appendChild(el("span", "", label));
    var s = el("select"); s.setAttribute("aria-label", label);
    values.forEach(function (v) { var o = el("option", "", v); o.value = v; s.appendChild(o); });
    s.value = window.JCOptions.get()[key];
    s.addEventListener("change", function () { var p = {}; p[key] = s.value; window.JCOptions.set(p); });
    wrap.appendChild(s); return wrap;
  }
  function build() {
    var panel = el("aside", "jc-panel"); panel.id = "jc-settings";
    panel.setAttribute("role", "dialog"); panel.setAttribute("aria-label", "Display settings");
    panel.appendChild(el("h2", "", "Settings"));
    panel.appendChild(field("Theme", "theme", ["system", "light", "dark"]));
    panel.appendChild(field("Accent", "accent", ["periwinkle", "gold", "cyan", "burgundy"]));
    panel.appendChild(field("Contrast", "contrast", ["normal", "high"]));
    panel.appendChild(field("Density", "density", ["compact", "comfortable", "spacious"]));
    panel.appendChild(field("Motion", "motion", ["full", "reduced"]));
    var fs = el("label", "jc-field"); fs.appendChild(el("span", "", "Font scale"));
    var range = el("input"); range.type = "range"; range.min = "0.85"; range.max = "1.3";
    range.step = "0.05"; range.value = window.JCOptions.get().fontScale;
    range.setAttribute("aria-label", "Font scale");
    range.addEventListener("input", function () { window.JCOptions.set({ fontScale: parseFloat(range.value) }); });
    fs.appendChild(range); panel.appendChild(fs);
    var reset = el("button", "jc-btn", "Reset to defaults");
    reset.addEventListener("click", function () { window.JCOptions.reset(); location.reload(); });
    panel.appendChild(reset);
    var toggle = el("button", "jc-btn jc-gear", "Settings");
    toggle.setAttribute("aria-expanded", "false");
    toggle.addEventListener("click", function () {
      var open = panel.classList.toggle("open");
      toggle.setAttribute("aria-expanded", String(open)); });
    document.body.appendChild(toggle); document.body.appendChild(panel);
  }
  document.addEventListener("DOMContentLoaded", build);
})();
