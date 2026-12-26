# JuniorDeck BOM
- Print: deck_well, deck_keys, deck_shell or deck_shell_field, deck_trit_band (PETG 0.2 mm)
- 16 pads class-compliant path (not shipped)
- 64 MX hotswap + keycaps
- 4 pot knobs 16 mm
- 10.1 in 1280x800 panel
- Compute: Raspberry Pi 4/5 or SFF PC under the desk
- USB audio 48 kHz when host exists
T0 ticket only. live=False.

---

## R1 DFM Engineering Review (`deck_shell.scad` vs `deck_shell_field.scad` vs `deck_shell_dfm.scad`)

Verified via `python3 cad/deck_dfm_gate.py --selftest` (`omega.launch = false`, `trit_mcu = false`, `0.20 mm` PETG, `0.40 mm` nozzle, zero supports):

| Feature / Constraint | `deck_shell.scad` (v0.2) | `deck_shell_field.scad` (v0.2) | `deck_shell_dfm.scad` (v0.3 Additive Fix) |
| :--- | :--- | :--- | :--- |
| **Top Deck & Geode Ring Connectivity** | **Defect:** Open top well pocket (`z = 7..17 mm`) leaves 16 `geode_ring` collars (`z = 14.8..16.0 mm`) floating `7.8 mm` in mid-air (`17` disconnected shells). | **Defect:** Same `z = 7..17 mm` open pocket leaves concentric rings (`z = 15..16 mm`) floating in air. | **PASS:** Bottom-loaded `8.3 mm` well pocket retains monolithic `2.0 mm` top deck (`z = 14..16 mm`); all rings & ribs fuse into `1` single manifold body. |
| **Pad Bore Clearance (`d = 18.6 mm`)** | Pass (`16` clear bores). | **Defect:** `flow()` `hull()` runs *after* `difference()`, bridging solid ribs across `18.6 mm` pad centers. | **PASS:** Pad through-bores subtract *after* `trit_flow_rib()` union; `0` bore obstructions. |
| **Left Trit-Band Slot Inner Wall** | **Thin (`0.90 mm`):** `2.1 mm` cut into `3.0 mm` wall (`< 1.60 mm` 4-perimeter PETG min). | **Thin (`0.90 mm`):** Same `3.0 - 2.1 = 0.90 mm` remaining skin. | **PASS (`2.10 mm`):** Left rail boss widened to `4.20 mm` (`>= 1.60 mm` 4-perimeter PETG standard). |
| **Build Plate Footprint (`256 x 256 mm`)** | `252.0 x 411.4 x 16.0 mm` (requires `>= 420 mm` bed). | `252.0 x 411.4 x 16.0 mm` (requires `>= 420 mm` bed). | **PASS:** `253.2 x 411.4 mm` (`split_part=0`) OR 2-piece M3-keyed split at `Y = 210.0 mm` (`253.2 x 210.0 mm` + `253.2 x 201.4 mm`) fitting any `256 x 256 mm` bed. |
| **Watertight Manifold Proof** | N/A | N/A | **PASS:** `0` open half-edges; exact Euler characteristic $\chi = V - E + F = 2 - 2g$ (`-126` for `g=64` MX plate, `-168` for `g=85` top shell). |

---

## Priced 7-Item Q1 2027 Physical Prototype BOM (USD, Single-Unit Off-the-Shelf)

| # | Subsystem | Specification & DFM Fit | Qty | Est. Unit (USD) | Ext. (USD) |
| :--- | :--- | :--- | :---: | ---: | ---: |
| **1** | **PETG Printed Enclosure Set** | `deck_shell_dfm.scad` (`split_part=1,2`), `deck_well.scad`, `deck_keys.scad` (`1.50 mm` MX plate), `deck_trit_band.scad` + `6x` M3x8 screws & M3 brass heat-set inserts (~`460 g` Matte Black/Translucent PETG @ \$22/kg + fasteners) | 1 set | \$14.50 | \$14.50 |
| **2** | **4x4 Velocity Pad Matrix (16 Pads)** | Silicone `4x4` conductive pad sheet (`18.0 mm` buttons on `24.0 mm` pitch matching `deck_well`) + class-compliant USB-MIDI / RP2040 matrix carrier (`trit_mcu = false` until opted in) | 1 kit | \$19.00 | \$19.00 |
| **3** | **8x8 Ortho Mechanical Key Matrix (64 Keys)** | `64x` Kailh/Gateron hot-swap MX sockets + `64x` tactile 5-pin MX switches (`14.0 x 14.0 mm` plate snap, `19.05 mm` pitch) + `64x` blank DSA PBT 1U keycaps + `1N4148` diodes | 1 kit | \$38.00 | \$38.00 |
| **4** | **4x Rotary Control Encoders & Knobs** | `4x` Bourns PEC11R / Alpha `10k` linear pots (`7.0 mm` bushing -> `8.0 mm` shell bore on `30.0 mm` centers) + `4x` `16.0 mm` knurled aluminum knobs (`6 mm` shaft) | 4 pcs | \$2.25 | \$9.00 |
| **5** | **10.1-inch `1280x800` IPS Display Panel** | `218.0 x 137.0 mm` active-bezel IPS LCD (`1280x800` 60 Hz) with compact HDMI + USB-C capacitive/power driver board seated in upper window ledge | 1 unit | \$54.00 | \$54.00 |
| **6** | **Local Edge Host Compute** | Raspberry Pi 5 (`8 GB` RAM, passive armor heatsink + 32 GB A2 microSD, or existing under-desk Linux Mint SFF PC @ \$0 incremental) | 1 unit | \$80.00 | \$80.00 |
| **7** | **48 kHz Class-Compliant USB Audio Interface** | Compact 2-in/2-out `24-bit / 48 kHz` USB-C class-compliant stereo DAC/line-in dongle + internal right-angle USB-C harness | 1 unit | \$18.00 | \$18.00 |
| — | **Total Q1 2027 Prototype BOM** | **With new Pi 5 8 GB host: \$232.50** · **With existing under-desk SFF/M4 host: \$152.50** (`live=False`, `mint=false`, \$0/mo recurring) | — | — | **\$232.50** |
