#!/usr/bin/env python3
"""Hardware-to-software seam emulator: /sys/block/zram0 attributes -> i2sd arena swap tolerance.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where the zram swap device's disksize,
  comp_algorithm, and mm_stat decide whether i2sd may let its arena pages
  swap to zram. Hardware classes: SBC arm64 (JuniorOS T4, small RAM, zram is
  common) and SFF host (JuniorHome T0). Not T13, not item 2 (no GGUF), not
  item 4 (no Asahi/MLX), not item 5. No other team file or earlier hwsw_* seam
  is imported, read, or wrapped; zram was not covered before.

What it emulates
  In-memory fixtures shaped like /sys/block/zram0 files: disksize (bytes),
  comp_algorithm (text, active entry in [brackets]), mm_stat (whitespace
  separated integers: orig_data_size compr_data_size mem_used_total
  mem_limit mem_used_max same_pages pages_compacted huge_pages). Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. disksize not a non-negative int, no bracketed algorithm, or mm_stat with
     fewer than 8 non-negative ints -> hold (unparsed).
  4. disksize 0 -> admit (no_zram): arena stays resident, no swap tolerance.
  5. mem_limit > 0 and mem_used_total >= 90% of mem_limit -> hold (zram_full).
  6. Ratio orig/compr below 1.5 (compr 0 counts as no data, ratio ok), or
     active algorithm lzo/lzo-rle with ratio below 2.0 -> soft (zram_poor):
     keep arena resident, no swap tolerance.
  7. Otherwise -> admit (zram_ok): arena may swap to zram.
  Rows pack decision and check states as 2-bit trit codes (four per byte,
  I2_S order, first code in low bits) and chain with close rule
  sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /sys or /proc reads, no zram device opened or reset, no swapon or
  swapoff, no mlock, no udev, no systemd, no sockets (binds are strings), no
  network fetch, no subprocess, no model pull, no GGUF download. Rows live in
  memory only. Flags mint, socket, layer_one, fetch, ue5_launch all False.
  JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_zram_mm_stat_i2sd_arena_swap_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_zram_mm_stat_i2sd_arena_swap_seam.py demo   # one line per fixture row
  Needs only Python 3.8+ stdlib.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys

RATE = 0.05
GENESIS = "0" * 16
BIND_OK = "127.0.0.1:8767"
CLASSES = ("sbc", "sff")
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}


def close(prev: str, pack: bytes, text: str) -> str:
    return hashlib.sha256(prev.encode("utf-8") + pack + text.encode("utf-8")).hexdigest()[:16]


def pack2(codes):
    codes = list(codes)
    while len(codes) % 4:
        codes.append(1)
    out = bytearray()
    for i in range(0, len(codes), 4):
        b = 0
        for j, c in enumerate(codes[i:i + 4]):
            assert c in (0, 1, 2)
            b |= c << (2 * j)
        out.append(b)
    return bytes(out)


def active_algo(text):
    m = re.search(r"\[([A-Za-z0-9_-]+)\]", text if isinstance(text, str) else "")
    return m.group(1) if m else None


def parse_stat(text):
    if not isinstance(text, str):
        return None
    parts = text.split()
    if len(parts) < 8 or not all(p.isdigit() for p in parts):
        return None
    return [int(p) for p in parts]


def decide(fx):
    """Return (decision, reason, codes)."""
    if fx.get("bind") != BIND_OK:
        return "reject", "bind_reject", [0]
    if fx.get("docker_sock"):
        return "reject", "docker_sock", [2, 0]
    if fx.get("cls") not in CLASSES:
        return "hold", "bad_class", [2, 2, 0]
    ds, algo, st = fx.get("disksize"), active_algo(fx.get("comp_algorithm")), parse_stat(fx.get("mm_stat"))
    if not isinstance(ds, int) or isinstance(ds, bool) or ds < 0 or algo is None or st is None:
        return "hold", "unparsed", [2, 2, 2, 0]
    if ds == 0:
        return "admit", "no_zram", [2, 2, 2, 2]
    orig, compr, used, limit = st[0], st[1], st[2], st[3]
    if limit > 0 and used * 10 >= limit * 9:
        return "hold", "zram_full", [2, 2, 2, 0]
    ratio = (orig / compr) if compr else None
    if ratio is not None and (ratio < 1.5 or (algo in ("lzo", "lzo-rle") and ratio < 2.0)):
        return "soft", "zram_poor", [2, 2, 2, 1]
    return "admit", "zram_ok", [2, 2, 2, 2]


def Z(ds, algo, stat):
    return dict(disksize=ds, comp_algorithm=algo, mm_stat=stat)


GB = 1 << 30
FIXTURES = [
    ("sbc_zstd_good", dict(cls="sbc", bind=BIND_OK, **Z(2 * GB, "lzo lzo-rle lz4 [zstd]", "1000000 250000 300000 0 400000 10 0 0")), "admit", "zram_ok"),
    ("sff_lz4_good", dict(cls="sff", bind=BIND_OK, **Z(4 * GB, "lzo lzo-rle [lz4] zstd", "900000 400000 450000 0 500000 5 0 0")), "admit", "zram_ok"),
    ("no_zram", dict(cls="sbc", bind=BIND_OK, **Z(0, "[lzo-rle]", "0 0 0 0 0 0 0 0")), "admit", "no_zram"),
    ("empty_zram", dict(cls="sbc", bind=BIND_OK, **Z(GB, "[zstd]", "0 0 0 0 0 0 0 0")), "admit", "zram_ok"),
    ("poor_ratio", dict(cls="sbc", bind=BIND_OK, **Z(GB, "[zstd]", "1000000 800000 850000 0 900000 0 0 0")), "soft", "zram_poor"),
    ("lzo_mid_ratio", dict(cls="sff", bind=BIND_OK, **Z(GB, "[lzo-rle] zstd", "1000000 600000 650000 0 700000 0 0 0")), "soft", "zram_poor"),
    ("zram_full", dict(cls="sbc", bind=BIND_OK, **Z(GB, "[zstd]", "1000000 300000 950000 1000000 950000 0 0 0")), "hold", "zram_full"),
    ("short_mm_stat", dict(cls="sff", bind=BIND_OK, **Z(GB, "[zstd]", "1000 500 600")), "hold", "unparsed"),
    ("no_active_algo", dict(cls="sff", bind=BIND_OK, **Z(GB, "lzo zstd", "1000 500 600 0 700 0 0 0")), "hold", "unparsed"),
    ("bad_class", dict(cls="x86mac", bind=BIND_OK, **Z(GB, "[zstd]", "1000 500 600 0 700 0 0 0")), "hold", "bad_class"),
    ("bind_any", dict(cls="sff", bind="0.0.0.0:8767", **Z(GB, "[zstd]", "1000 500 600 0 700 0 0 0")), "reject", "bind_reject"),
    ("docker_sock", dict(cls="sff", bind=BIND_OK, docker_sock=True, **Z(GB, "[zstd]", "1000 500 600 0 700 0 0 0")), "reject", "docker_sock"),
]


def run():
    prev, rows, fails = GENESIS, [], []
    for name, fx, want_d, want_r in FIXTURES:
        d, reason, codes = decide(fx)
        pk = pack2(codes)
        prev = close(prev, pk, "%s|%s|%s" % (name, d, reason))
        rows.append({"name": name, "decision": d, "reason": reason, "pack": pk.hex(), "close": prev})
        if (d, reason) != (want_d, want_r):
            fails.append(name)
    pack_ok = pack2([2, 1, 0, 2]) == bytes([2 | (1 << 2) | (0 << 4) | (2 << 6)])
    return rows, fails, pack_ok, prev


if __name__ == "__main__":
    rows, fails, pack_ok, tip = run()
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in rows:
            print("%-16s %-6s %-12s pack=%s close=%s" % (r["name"], r["decision"], r["reason"], r["pack"], r["close"]))
    ok = not fails and pack_ok and not any(FLAGS.values())
    print(json.dumps({"rate": RATE, "bind": BIND_OK, "flags": FLAGS, "rows": len(rows),
                      "pack_order_ok": pack_ok, "fail": fails, "pass": ok, "tip_close": tip}))
    sys.exit(0 if ok else 1)
