#!/usr/bin/env python3
"""hwsw cpufreq governor + thermal trip -> i2sd admit seam (hardware-to-software).

Roadmap: JuniorHome docs/ROADMAP.md item 3 (i2sd userspace on 127.0.0.1:8767).

Emulates: a fake /sys/devices/system/cpu/cpu*/cpufreq tree (governor, cur/max freq)
and a fake /sys/class/thermal zone (temp, passive trip) built in a temp dir, then a
pure function that decides whether i2sd admits spool work (admit / throttle / reject)
and how many worker threads it may use on SBC (JuniorOS T4) or SFF host (T0).
Does not touch: real /sys, real devices, sockets, bitnetd, any other team file, the
network. The i2sd bind address is only a string constant (127.0.0.1:8767); nothing opens it.
Run: python3 scripts/hwsw_cpufreq_thermal_i2sd_admit_seam.py   (self-test; exit 0 = pass)
"""
import hashlib, os, sys, tempfile

BIND = "127.0.0.1:8767"
FLAGS = dict(mint=False, socket=False, layer_one=False, fetch=False, ue5_launch=False)
RATE = 0.05


def _w(p, v):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(str(v) + "\n")


def build(root, cpus, temp_mc, passive_mc, crit_mc=95000):
    for i, (gov, cur, mx) in enumerate(cpus):
        d = os.path.join(root, "cpu", "cpu%d" % i, "cpufreq")
        _w(d + "/scaling_governor", gov)
        _w(d + "/scaling_cur_freq", cur)
        _w(d + "/cpuinfo_max_freq", mx)
    z = os.path.join(root, "thermal", "thermal_zone0")
    _w(z + "/temp", temp_mc)
    _w(z + "/trip_point_0_temp", passive_mc)
    _w(z + "/trip_point_0_type", "passive")
    _w(z + "/trip_point_1_temp", crit_mc)
    _w(z + "/trip_point_1_type", "critical")


def _r(p):
    with open(p) as f:
        return f.read().strip()


def decide(root):
    cpus = sorted(d for d in os.listdir(os.path.join(root, "cpu")) if d.startswith("cpu"))
    ratios, govs = [], set()
    for c in cpus:
        b = os.path.join(root, "cpu", c, "cpufreq")
        govs.add(_r(b + "/scaling_governor"))
        ratios.append(int(_r(b + "/scaling_cur_freq")) / int(_r(b + "/cpuinfo_max_freq")))
    z = os.path.join(root, "thermal", "thermal_zone0")
    temp = int(_r(z + "/temp"))
    passive = int(_r(z + "/trip_point_0_temp"))
    crit = int(_r(z + "/trip_point_1_temp"))
    n = len(cpus)
    if temp >= crit:
        return ("reject", 0, "critical trip")
    if temp >= passive:
        return ("throttle", max(1, n // 4), "passive trip")
    if "powersave" in govs and min(ratios) < 0.5:
        return ("throttle", max(1, n // 2), "powersave at low freq")
    return ("admit", max(1, n - 1), "ok")


def close(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]


def main():
    rows = [
        ("sbc_cool_perf", [("performance", 1800000, 1800000)] * 4, 55000, 80000, ("admit", 3)),
        ("sbc_passive", [("performance", 1800000, 1800000)] * 4, 82000, 80000, ("throttle", 1)),
        ("sbc_critical", [("performance", 1200000, 1800000)] * 4, 96000, 80000, ("reject", 0)),
        ("sbc_powersave_low", [("powersave", 600000, 1800000)] * 4, 50000, 80000, ("throttle", 2)),
        ("sff_cool", [("schedutil", 3000000, 4500000)] * 8, 60000, 90000, ("admit", 7)),
        ("sff_passive", [("schedutil", 4000000, 4500000)] * 8, 91000, 90000, ("throttle", 2)),
        ("one_cpu_throttle_floor", [("performance", 1000000, 1000000)], 85000, 80000, ("throttle", 1)),
    ]
    ok = 0
    prev = "0" * 16
    for name, cpus, t, p, want in rows:
        with tempfile.TemporaryDirectory() as root:
            build(root, cpus, t, p)
            got = decide(root)
        good = got[:2] == want
        ok += good
        prev = close(prev, name, "%s/%d" % got[:2])
        print("%-24s %-9s threads=%d %s" % (name, got[0], got[1], "PASS" if good else "FAIL"))
    assert all(v is False for v in FLAGS.values()) and RATE == 0.05 and BIND.startswith("127.0.0.1")
    print("self-test %d/%d close %s" % (ok, len(rows), prev))
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
