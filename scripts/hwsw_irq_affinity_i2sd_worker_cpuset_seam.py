#!/usr/bin/env python3
"""Hardware-to-software seam emulator: /proc/interrupts + smp_affinity_list -> i2sd worker CPU set.

Roadmap item
  JuniorHome docs/ROADMAP.md item 3, "i2sd userspace - 127.0.0.1:8767. No
  docker.sock.", at the seam where per-CPU interrupt counts (USB xHCI for
  USB sound/HID headed to JuniorDeck, NIC, mmc/emmc spool) decide which CPUs
  the i2sd workers may use. Hardware classes: SBC arm64 (JuniorOS T4) and
  SFF host (JuniorHome T0). Not T13, not item 2 (no GGUF), not item 4 (no
  Asahi/MLX), not item 5. No other team file or earlier hwsw_* seam is
  imported, read, or wrapped; IRQ affinity was not covered before.

What it emulates
  In-memory fixtures shaped like /proc/interrupts rows (irq label, name,
  per-CPU counts) and smp_affinity_list strings ("0-1,3"). Rules, in order:
  1. Bind must be exactly 127.0.0.1:8767, else reject (bind_reject).
     docker_sock True -> reject (docker_sock).
  2. Class must be "sbc" or "sff", else hold (bad_class).
  3. Unparseable counts or affinity list -> hold (unparsed).
  4. Hot CPUs: a CPU whose share of USB/sound/hid/mmc interrupts is >= 50%
     of that class total is hot and is excluded from the worker set.
  5. Worker set = online CPUs minus hot CPUs, intersected with every
     affinity list that pins an IRQ the workers must not share (none here:
     only the hot exclusion applies). Empty set -> soft with CPU 0 only
     (all_hot).
  6. Hot exclusion left no change -> admit; some CPUs excluded -> soft
     (steered); otherwise admit. Threads = min(wanted, len(set)), SBC cap 4,
     SFF cap 8; hold/reject gives 0. Rows pack decision and check states as
     2-bit trit codes (four per byte, I2_S order, first code in low bits)
     and chain with close rule sha256(prev || pack || text)[:16] at rate 0.05.

What it does not touch
  No real /proc or /sys reads, no smp_affinity writes, no irqbalance, no
  taskset or sched_setaffinity, no systemd, no sockets (binds are strings),
  no device opened, no network fetch, no subprocess, no model pull, no GGUF
  download. Rows live in memory only. Flags mint, socket, layer_one, fetch,
  ue5_launch all False. JuniorSolana and the profile repo are untouched.

How to run
  python3 scripts/hwsw_irq_affinity_i2sd_worker_cpuset_seam.py        # self-test, JSON, exit 0 on pass
  python3 scripts/hwsw_irq_affinity_i2sd_worker_cpuset_seam.py demo   # one line per fixture row
"""
import hashlib
import json
import sys

BIND = "127.0.0.1:8767"
RATE = 0.05
FLAGS = {"mint": False, "socket": False, "layer_one": False, "fetch": False, "ue5_launch": False}
CAPS = {"sbc": 4, "sff": 8}
HOT_WORDS = ("xhci", "usb", "snd", "hda", "hid", "mmc")
CODE = {"admit": 0, "soft": 1, "hold": 2, "reject": 3}


def parse_list(s):
    """Parse a kernel cpu list like '0-1,3' into a set; raise ValueError if bad."""
    out = set()
    if not isinstance(s, str) or not s.strip():
        raise ValueError("empty")
    for part in s.strip().split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            if a < 0 or b < a:
                raise ValueError("range")
            out.update(range(a, b + 1))
        else:
            v = int(part)
            if v < 0:
                raise ValueError("neg")
            out.add(v)
    return out


def decide(row):
    if row.get("bind") != BIND:
        return "reject", "bind_reject", 0, []
    if row.get("docker_sock"):
        return "reject", "docker_sock", 0, []
    if row.get("cls") not in CAPS:
        return "hold", "bad_class", 0, []
    try:
        online = parse_list(row["online"])
        irqs = []
        for name, counts, aff in row["irqs"]:
            if not isinstance(counts, list) or any((not isinstance(c, int)) or c < 0 for c in counts):
                raise ValueError("counts")
            parse_list(aff)
            irqs.append((name, counts))
    except (ValueError, KeyError, TypeError):
        return "hold", "unparsed", 0, []
    per_cpu = {c: 0 for c in online}
    for name, counts in irqs:
        if any(w in name.lower() for w in HOT_WORDS):
            for c in online:
                if c < len(counts):
                    per_cpu[c] += counts[c]
    total = sum(per_cpu.values())
    hot = sorted(c for c, v in per_cpu.items() if total > 0 and v * 2 >= total and len(online) > 1)
    workers = sorted(online - set(hot))
    if not workers:
        return "soft", "all_hot", 1, [min(online)]
    threads = min(row.get("wanted", 8), len(workers), CAPS[row["cls"]])
    if hot:
        return "soft", "steered", threads, workers
    return "admit", "ok", threads, workers


FIXTURES = [
    {"id": "sbc_usb_hot_cpu0", "bind": BIND, "cls": "sbc", "online": "0-3", "wanted": 4,
     "irqs": [["xhci-hcd:usb1", [900, 10, 5, 5], "0"], ["eth0", [10, 10, 10, 10], "0-3"]]},
    {"id": "sbc_spread_admit", "bind": BIND, "cls": "sbc", "online": "0-3", "wanted": 4,
     "irqs": [["xhci-hcd:usb1", [100, 100, 100, 100], "0-3"]]},
    {"id": "sff_snd_hid_cpu2", "bind": BIND, "cls": "sff", "online": "0-7", "wanted": 8,
     "irqs": [["snd_hda_intel", [0, 0, 700, 0, 0, 0, 0, 0], "2"], ["i8042 hid", [0, 0, 50, 50, 0, 0, 0, 0], "2-3"]]},
    {"id": "sff_no_irqs_admit", "bind": BIND, "cls": "sff", "online": "0-7", "wanted": 8, "irqs": []},
    {"id": "sbc_mmc_cpu1_wanted2", "bind": BIND, "cls": "sbc", "online": "0-3", "wanted": 2,
     "irqs": [["mmc0", [5, 500, 5, 5], "1"]]},
    {"id": "single_cpu_no_exclude", "bind": BIND, "cls": "sbc", "online": "0", "wanted": 4,
     "irqs": [["xhci-hcd:usb1", [900], "0"]]},
    {"id": "sbc_sparse_online", "bind": BIND, "cls": "sbc", "online": "0,2-3", "wanted": 4,
     "irqs": [["usb", [800, 0, 10, 10], "0"]]},
    {"id": "bind_wild", "bind": "0.0.0.0:8767", "cls": "sbc", "online": "0-3", "wanted": 4, "irqs": []},
    {"id": "docker_sock", "bind": BIND, "cls": "sff", "online": "0-7", "wanted": 8, "docker_sock": True, "irqs": []},
    {"id": "bad_class", "bind": BIND, "cls": "mac", "online": "0-3", "wanted": 4, "irqs": []},
    {"id": "bad_affinity", "bind": BIND, "cls": "sbc", "online": "0-3", "wanted": 4,
     "irqs": [["usb", [1, 1, 1, 1], "3-1"]]},
    {"id": "bad_counts", "bind": BIND, "cls": "sbc", "online": "0-3", "wanted": 4,
     "irqs": [["usb", [1, "x", 1, 1], "0"]]},
]

EXPECT = {
    "sbc_usb_hot_cpu0": ("soft", 3), "sbc_spread_admit": ("admit", 4), "sff_snd_hid_cpu2": ("soft", 7),
    "sff_no_irqs_admit": ("admit", 8), "sbc_mmc_cpu1_wanted2": ("soft", 2), "single_cpu_no_exclude": ("admit", 1),
    "sbc_sparse_online": ("soft", 2), "bind_wild": ("reject", 0), "docker_sock": ("reject", 0),
    "bad_class": ("hold", 0), "bad_affinity": ("hold", 0), "bad_counts": ("hold", 0),
}


def pack(codes):
    out = bytearray((len(codes) + 3) // 4)
    for i, c in enumerate(codes):
        out[i // 4] |= (c & 3) << (2 * (i % 4))
    return bytes(out)


def close(prev, pk, text):
    return hashlib.sha256(prev.encode() + pk + text.encode()).hexdigest()[:16]


def run(prev="genesis"):
    rows, tip = [], prev
    for fx in FIXTURES:
        dec, why, threads, workers = decide(fx)
        pk = pack([CODE[dec], min(threads, 3)])
        text = "%s|%s|%s|%d|%s" % (fx["id"], dec, why, threads, ",".join(map(str, workers)))
        tip = close(tip, pk, text)
        rows.append({"id": fx["id"], "decision": dec, "why": why, "threads": threads, "workers": workers, "close": tip})
    return rows, tip


def self_test():
    rows, tip = run()
    rows2, tip2 = run()
    checks = {r["id"]: (r["decision"], r["threads"]) == EXPECT[r["id"]] for r in rows}
    checks["deterministic"] = tip == tip2
    checks["flags_false"] = not any(FLAGS.values())
    checks["rate"] = RATE == 0.05
    checks["pack_order"] = pack([1, 2, 3, 0]) == bytes([0b00111001])
    checks["parse"] = parse_list("0-1,3") == {0, 1, 3}
    ok = all(checks.values())
    print(json.dumps({"ok": ok, "passed": sum(checks.values()), "total": len(checks), "tip_close": tip,
                      "failed": [k for k, v in checks.items() if not v]}))
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        for r in run()[0]:
            print(json.dumps(r))
        sys.exit(0)
    sys.exit(self_test())
