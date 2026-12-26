# Palette audit and maroon / amber accent options

Protocol: goldend-osai-omega/1

Status: goldend picked as the default accent by the owner. "off" stays selectable.
Rule from the owner: the greyscale base stays exactly as it is. Maroon and amber are accents
only for new additions (header bar, footer status bar, left nav active item, right control pane,
window chips and controls).

## 1. Current greyscale base (native GTK4 app)

The native app sets no colours of its own except one error red. It uses the GTK "Adwaita" dark
theme. Values sampled from a screenshot on Xvfb (screens/palette/00_current_look.png):

| role | value |
|---|---|
| header bar | #292929 (top edge #2b2b2b / #2d2d2d) |
| left nav (sidebar) | #313131 |
| main surface | #353535 |
| text | #eeeeec |
| dim text | #a6a6a5 |
| active nav item (GTK default accent, blue) | #15539e |
| error label (native/jhapp/main.py:38) | #e05050 |

The native app's own CSS is only native/jhapp/main.py lines 35-39 (sidebar width, row padding,
label.error).

## 2. Inventory: where warm hues already exist

Scan: 1,245 UI source files (native/jhapp, native/jhcore, native/packaging, launcher/, ui/,
surfaces/, SwiftApp, swift-sources/*, and the sibling repos FrameForge, FrameForge2D, JuniorLLM,
JuniorOmega, JuniorStock, read-only). 506 colour hits.

Named "maroon", "burgundy" or "oxblood": none in any project source.

### Maroon / oxblood family (dark red-browns and browns)

| hex | file | role |
|---|---|---|
| #6a2818 | repos/FrameForge/web3d-grok/data/roster.json:35 | emberfall stage sky (closest true oxblood, hue 12) |
| #7a3812 | repos/FrameForge2D/site/js/adapter.js:1598 | fire gradient end |
| #3a2418 | repos/FrameForge2D/site/css/app.css:116,132 | button / panel fill |
| #2a1810 | repos/FrameForge2D/site/js/adapter.js:1626 | outline |
| #2a1a12 | repos/FrameForge2D/site/pi.html:13 | fight frame background |
| #24160e | repos/FrameForge2D/site/css/app.css:187,192 | kbd / input background |
| #1a0c08 | repos/FrameForge/web3d-grok/styles.css:61,140 | text on ember buttons |
| #4a3428 | repos/FrameForge/data/look/palettes.json:7 | "vesper" character primary (brown) |
| #5a4034, #4a3a30 | repos/FrameForge/web3d-grok/data/roster.json:33,36 | stage browns |

### Amber / ember / gold family

| hex | file | role |
|---|---|---|
| #e07a4a | JuniorHome-full/launcher/static/index.html:5 (--ember); ui/home.css:8 | ember accent of the web launcher |
| #d9b35a | JuniorHome-full/launcher/static/index.html:5 (--gold) | gold accent of the web launcher |
| #f2c94c | JuniorHome-full/launcher/static/index.html:5 (--warn) | warning |
| #d8a24a | native/packaging/juniorhome.svg:3 | app icon house fill |
| #d9804c | native/jhapp/widgets.py:143 (0.85, 0.5, 0.3) | default mesh colour |
| #ff994c | native/jhapp/screens.py:135, 438 (1.0, 0.6, 0.3) | trit chart line, plot palette |
| #ffcc66 | native/jhapp/screens.py:206 (1.0, 0.8, 0.4) | point cloud colour |
| #e6c35c | ui/dash.html:6, ui/markets.html:6 (--gold) | gold headings / links |
| #d07040 | repos/FrameForge/data/look/palettes.json:22 | "forge" accent |
| #e07a47 | repos/FrameForge/blender_ext/jc_blender.py:39; JuniorOmega blender | ember material |
| #c4a35a | repos/FrameForge/web3d-grok/js/view.js:4 (PAL.gold) | gold sparks |
| #f0b060 | repos/FrameForge/web3d-grok/styles.css:168 | ember in protan colour-blind mode |
| #b08a3a | repos/FrameForge2D/site/css/app.css:8 (--gold) | header / link gold |
| #d9a05a, #e0a040 | repos/FrameForge2D/site/js/kernel.json:137-138 | stage platform / far colours |
| #d4ad36 | JuniorOmega swift_app/Views/OmniView.swift, ScannerView.swift; blender | gold text and buttons |
| #d4af37 | repos/JuniorOmega/ui_controller.py:36 | "Sovereign Gold" |
| amber-400 (#fbbf24) | repos/JuniorStock/src/juniorstock/ui/public/index.html:20-46 | Tailwind amber utility classes |

Swift: only JuniorOmega's views carry colour (gold #d4ad36 on #0a0a0a). JuniorHome, JuniorLLM
Swift sources define no colours.

## 3. Options

Contrast is WCAG 2.x. Text targets: 4.5:1 for normal text, 3:1 for UI parts such as focus rings
and rules. Deep maroons cannot reach 3:1 against the grey base as lines or text (e.g. #6a2818 on
#353535 is 1.13:1), so maroons are used as fills behind light text, and the "-1" trit uses a
light maroon tint.

### Option A "ember"

Built from the launcher --ember #e07a4a and the FrameForge emberfall oxblood #6a2818.

| step | maroon | amber |
|---|---|---|
| deep | #3a160e | #8a4a22 |
| fill | #6a2818 | #e07a4a |
| mid / main | #8c3a24 | #f0b060 |
| tint / light | #d08a80 | #f6c88a |

### Option B "burgundy"

True maroon hue (~352) with the launcher gold #d9b35a.

| step | maroon | amber |
|---|---|---|
| deep | #2e1218 | #8a6a2a |
| fill | #5e2230 | #d9b35a |
| mid / main | #7a2e3c | #e6c98a |
| tint / light | #d99aa0 | #f2e0b8 |

### Option C "goldend"

JuniorOmega sovereign gold (#d4ad36 / #d4af37) with oxblood, amber-forward.

| step | maroon | amber |
|---|---|---|
| deep | #3b1416 | #8a7020 |
| fill | #722f37 | #d4ad36 |
| mid / main | #8c3a46 | #e6c35c |
| tint / light | #d68e95 | #f2dc92 |

### Roles (same mapping in every option)

| role | source |
|---|---|
| header fill | maroon deep |
| header rule (2 px under header) and footer rule | amber mid (ember: #e07a4a) |
| protocol label in header | amber light |
| chips 127.0.0.1 and model slot | maroon fill, light text |
| chip "paper" | amber outline and text |
| active nav item (left pane) | maroon fill, amber bar on the left edge |
| focus ring | amber main |
| warning | amber main |
| trit +1 / 0 / -1 | amber main / grey #a6a6a5 / maroon tint |
| chart lines (reserved) | same as trit coding |

### Contrast ratios

| pair | ember | burgundy | goldend |
|---|---|---|---|
| text #eeeeec on header fill | 13.89 | 14.87 | 13.93 |
| text #eeeeec on active nav | 9.37 | 10.34 | 8.30 |
| text #eeeeec on chip fill | 9.37 | 10.34 | 8.30 |
| protocol label (amber light) on header fill | 10.41 | 13.27 | 11.89 |
| header rule (amber) vs base header #292929 | 4.89 | 7.31 | 6.81 |
| amber nav bar vs active nav fill | 5.74 | 6.04 | 5.66 |
| focus ring vs surface #353535 | 6.47 | 6.16 | 7.20 |
| focus ring vs sidebar #313131 | 6.87 | 6.53 | 7.64 |
| trit +1 vs pane #313131 | 6.87 | 8.11 | 7.64 |
| trit 0 (#a6a6a5) vs pane #313131 | 5.34 | 5.34 | 5.34 |
| trit -1 vs pane #313131 | 4.73 | 5.62 | 5.06 |
| warning vs surface #353535 | 6.47 | 7.64 | 7.20 |
| active nav fill vs sidebar #313131 (fill edge only) | 1.20 | 1.08 | 1.35 |
| header fill vs base header #292929 (fill edge only) | 1.11 | 1.19 | 1.11 |

Notes:
- Every text pair is above 4.5:1 and every amber rule / focus ring is above 3:1.
- The dark maroon fills are close in luminance to the grey base (about 1.1-1.35:1 at the edge).
  They read as a hue change, not a brightness change. The amber rule under the header and the
  amber bar on the active nav item carry the edge, and both are above 4.8:1 against the grey.
- Trit +1 and -1 differ by hue more than by luminance (about 1.4-1.7:1 between them). The sign
  text (+1 / 0 / -1) always stays visible, so colour is never the only cue.

## 4. Implementation

- Default accent is "goldend" when neither accent.json nor JH_ACCENT is set.
  "off" stays selectable: it loads no accent CSS, so colours are the greyscale base.
  The new header chips, footer and right pane are present in "off" too, in plain greyscale.
- Choose with the "accent:" drop-down in the header (saved to <config dir>/accent.json) or
  env JH_ACCENT=off|ember|burgundy|goldend.
- Code: native/jhapp/theme.py (palettes, CSS, contrast helper), native/jhapp/panes.py
  (header, footer, right control pane).

The right control pane scrolls as a whole, with its scrollbar always shown.
