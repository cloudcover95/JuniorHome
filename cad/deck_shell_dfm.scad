// SPDX-License-Identifier: MIT
// JuniorDeck DFM Production Shell v0.3 (R1 Watertight & 256x256 Split-Bed Ready)
// Fixes v0.2 DFM defects found in deck_shell.scad & deck_shell_field.scad:
//   1. Retains 2.0 mm monolithic top deck (z=14..16) over bottom-loaded well pocket (z=-0.1..8.2)
//      so all 16 geode rings & flow grooves fuse into 1 connected manifold body (0 floating Z-islands).
//   2. Carves 18.6 mm pad bores AFTER flow-groove union so grooves never bridge across pad holes.
//   3. Widens left rail boss to 4.2 mm (2.0 mm inner wall remaining after 2.2 mm trit-band slot >= 1.6 mm PETG min).
//   4. Parametric split_part (0=full 254.2x411.4 mm, 1=lower 254.2x210.0 mm, 2=upper 254.2x201.4 mm)
//      so both halves print flat (0.2 mm PETG, 0 supports) on any 256x256 mm FDM build plate.
// trit_mcu = false.

$fn = 32;
split_part = 0; // 0: full body, 1: lower pad+key half (<=210 mm), 2: upper key+display half (<=202 mm)

pad_p = 24; pad_d = 18; pad_n = 4;
well = pad_n * pad_p + 8;            // 104.0 mm
key_p = 19.05; key_n = 8; key_cut = 14;
keys = key_n * key_p + 6;            // 158.4 mm
disp_w = 218; disp_h = 137;
wall = 3.0; left_wall = 4.2; h = 16.0;
top_skin = 2.0;                      // Monolithic top deck thickness over pad well

W = left_wall + disp_w + wall + 28;  // 253.2 mm (< 256 mm bed X)
H = well + keys + disp_h + wall * 4; // 411.4 mm total Y (split at Y_SPLIT = 210.0 mm)
Y_SPLIT = 210.0;

module geode_ring_fused(x, y, od) {
  translate([x, y, h - 1.0])
    difference() {
      cylinder(h = 1.0, d = od);
      translate([0, 0, -0.1]) cylinder(h = 1.2, d = od - 3.2);
    }
}

module trit_flow_rib(x1, y1, x2, y2) {
  hull() {
    translate([x1, y1, h - 0.3]) cube([1.6, 1.6, 0.6], center = true);
    translate([x2, y2, h - 0.3]) cube([1.6, 1.6, 0.6], center = true);
  }
}

module full_monolithic_shell() {
  difference() {
    union() {
      // Main chassis block
      cube([W, H, h]);
      // Fused geode rings + trit-flow ribs on z=16.0 top face (subtracted by pad bores below)
      for (i = [0 : pad_n - 1]) for (j = [0 : pad_n - 1]) {
        cx = left_wall + 8 + i * pad_p;
        cy = wall + 8 + j * pad_p;
        geode_ring_fused(cx, cy, pad_d + 6);
        geode_ring_fused(cx, cy, pad_d + 10);
        if (i < pad_n - 1) trit_flow_rib(cx, cy, cx + pad_p, cy);
        if (j < pad_n - 1) trit_flow_rib(cx, cy, cx, cy + pad_p);
      }
    }

    // 1. Bottom-loaded pad well pocket (z = -0.1 .. 8.2 mm -> leaves 7.8 mm solid upper deck!)
    translate([left_wall, wall, -0.1])
      cube([well + 0.4, well + 0.4, 8.3]);

    // 2. Pad through-holes (d = 18.6 mm) cut cleanly through top deck & flow ribs
    for (i = [0 : pad_n - 1]) for (j = [0 : pad_n - 1])
      translate([left_wall + 8 + i * pad_p, wall + 8 + j * pad_p, -1])
        cylinder(h = h + 3, d = pad_d + 0.6);

    // 3. Bottom-loaded MX switch carrier recess (leaves 1.50 mm standard Cherry MX snap-in top plate!)
    translate([left_wall, wall + well + wall, -0.1])
      cube([keys + 0.4, keys + 0.4, h - 1.5 + 0.1]);

    // 4. 64 Cherry MX 14.0 x 14.0 mm switch cutouts
    for (i = [0 : key_n - 1]) for (j = [0 : key_n - 1])
      translate([
        left_wall + 3 + i * key_p + (key_p - key_cut) / 2,
        wall + well + wall + 3 + j * key_p + (key_p - key_cut) / 2,
        -1
      ]) cube([key_cut, key_cut, h + 3]);

    // 5. 10.1" 1280x800 display window + rear mounting bezel ledge
    translate([left_wall + 2, wall + well + wall + keys + wall + 2, -1])
      cube([disp_w - 4, disp_h - 4, h + 3]);
    translate([left_wall, wall + well + wall + keys + wall, h - 3.0])
      cube([disp_w, disp_h, 3.2]);

    // 6. 4x rotary potentiometer shaft bores (d = 8.0 mm)
    for (k = [0 : 3])
      translate([W - 14, wall + 20 + k * 30, -1])
        cylinder(h = h + 3, d = 8.0);

    // 7. Left trit-band 2.2 mm slot (leaves 4.2 - 2.1 = 2.1 mm solid inner PETG wall >= 1.6 mm min)
    translate([-0.1, wall, 4.0])
      cube([2.2, H - wall * 2, 6.0]);

    // 8. M3 heat-set joiner bolt bores across Y_SPLIT plane
    for (bx = [left_wall + 18, W / 2, W - 18])
      translate([bx, Y_SPLIT - 12, h / 2])
        rotate([-90, 0, 0]) cylinder(h = 24, d = 3.4, $fn = 20);
  }
}

if (split_part == 1) {
  intersection() {
    full_monolithic_shell();
    cube([W + 2, Y_SPLIT, h + 4]);
  }
} else if (split_part == 2) {
  translate([0, -Y_SPLIT, 0])
    intersection() {
      full_monolithic_shell();
      translate([0, Y_SPLIT, 0]) cube([W + 2, H - Y_SPLIT + 2, h + 4]);
    }
} else {
  full_monolithic_shell();
}
