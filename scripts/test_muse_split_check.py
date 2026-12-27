#!/usr/bin/env python3
"""Tests for scripts/muse_split_check.py.

Positive: the canonical 4-repo split passes.
Negative: each locked invariant or rule, when violated in a scratch copy of
the federation, makes the checker exit 1 and name the rule.

Usage:
  python3 scripts/test_muse_split_check.py --federation DIR
DIR holds goldend/, JuniorLand/, JuniorSea/, JuniorHome/. Copies are made in a
temp dir; the source checkouts are only read. Stdlib only, no network.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CHECK = HERE / "muse_split_check.py"
REPOS = ("goldend", "JuniorLand", "JuniorSea", "JuniorHome")


def run_check(fed: Path) -> Tuple[int, str]:
    p = subprocess.run([sys.executable, str(CHECK), "--federation", str(fed)],
                       capture_output=True, text=True, timeout=300)
    return p.returncode, p.stdout + p.stderr


def append(rel: str, text: str) -> Callable[[Path], None]:
    def f(fed: Path) -> None:
        with (fed / rel).open("a", encoding="utf-8") as fh:
            fh.write("\n" + text + "\n")
    return f


def replace(rel: str, old: str, new: str) -> Callable[[Path], None]:
    def f(fed: Path) -> None:
        p = fed / rel
        s = p.read_text(encoding="utf-8")
        if old not in s:
            raise AssertionError(f"{rel}: {old!r} not found")
        p.write_text(s.replace(old, new, 1), encoding="utf-8")
    return f


def touch(rel: str, text: str = "") -> Callable[[Path], None]:
    def f(fed: Path) -> None:
        p = fed / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return f


def remove_repo(repo: str) -> Callable[[Path], None]:
    return lambda fed: shutil.rmtree(fed / repo)


# (name, mutation, expected exit, expected rule in output)
NEGATIVE: List[Tuple[str, Callable[[Path], None], int, str]] = [
    ("protocol changed in goldend pin",
     replace("goldend/.trit/pin_core.toml", 'protocol = "goldend-osai-omega/1"', 'protocol = "goldend-osai-omega/2"'),
     1, "invariants"),
    ("protocol changed in JuniorSea protocol.py",
     replace("JuniorSea/src/juniorsea/protocol.py", 'PROTOCOL_ID = "goldend-osai-omega/1"', 'PROTOCOL_ID = "other/1"'),
     1, "invariants"),
    ("rate changed in JuniorLand pin",
     replace("JuniorLand/.trit/pin_core.toml", "rate = 0.05", "rate = 0.10"),
     1, "invariants"),
    ("rate changed in goldend protocol.py",
     replace("goldend/src/goldend/protocol.py", "RATE = 0.05", "RATE = 0.5"),
     1, "invariants"),
    ("model_pull true in JuniorHome pin",
     replace("JuniorHome/.trit/pin_core.toml", "model_pull = false", "model_pull = true"),
     1, "invariants"),
    ("model_pull True in JuniorLand FLAGS",
     replace("JuniorLand/src/juniorland/protocol.py", '"model_pull": False', '"model_pull": True'),
     1, "invariants"),
    ("bind 0.0.0.0 in JuniorSea pin",
     replace("JuniorSea/.trit/pin_core.toml", 'bind = "127.0.0.1"', 'bind = "0.0.0.0"'),
     1, "invariants"),
    ("bind_host 0.0.0.0 in JuniorHome pin",
     replace("JuniorHome/.trit/pin_core.toml", 'bind_host = "127.0.0.1"', 'bind_host = "0.0.0.0"'),
     1, "invariants"),
    ("goldend C11 trit kernel removed",
     lambda fed: (fed / "goldend/csrc/goldend_trit.c").unlink(),
     1, "split_goldend_c_kernel"),
    ("JuniorLand ships a C source",
     touch("JuniorLand/csrc/land_kernel.c", "/* c */\n"),
     1, "rule3_land_sea_c_kernel"),
    ("JuniorSea README calls Sea a C kernel",
     append("JuniorSea/README.md", "JuniorSea is a C11 kernel for hydrodynamics."),
     1, "rule3_land_sea_c_kernel"),
    ("JuniorLand README calls Land a C kernel",
     append("JuniorLand/README.md", "JuniorLand ships a compiled C kernel."),
     1, "rule3_land_sea_c_kernel"),
    ("JuniorLand Touring engine removed",
     lambda fed: (fed / "JuniorLand/src/juniorland/touring_sim.py").unlink(),
     1, "split_domain_engine"),
    ("JuniorSea SeaCraft engine removed",
     lambda fed: (fed / "JuniorSea/src/juniorsea/seacraft_sim.py").unlink(),
     1, "split_domain_engine"),
    ("JuniorHome gains a Linux kernel tree marker (Kconfig)",
     touch("JuniorHome/Kconfig", "# linux kernel\n"),
     1, "rule1_home_kernel_tree"),
    ("JuniorHome gains arch/ and init/main.c",
     touch("JuniorHome/init/main.c", "/* kernel */\n"),
     1, "rule1_home_kernel_tree"),
    ("JuniorHome doc calls it a Linux kernel tree",
     append("JuniorHome/docs/MUSE_ENGINE_WORKFLOW.md", "JuniorHome is the Linux kernel tree for the suite."),
     1, "rule1_home_kernel_tree"),
    ("JuniorHome linux_kernel_tree flag true",
     append("JuniorHome/docs/MUSE_ENGINE_WORKFLOW.md", '"linux_kernel_tree": true'),
     1, "rule1_home_kernel_tree"),
    ("hid_on_equity true in JuniorLand pin",
     replace("JuniorLand/.trit/pin_core.toml", "hid_on_equity = false", "hid_on_equity = true"),
     1, "rule2_hid_equity"),
    ("crispy-mouse wired into JuniorHome equity path",
     append("JuniorHome/kernel/stock/privilege_split.py", "from crispy_mouse import hid_macro  # crispy-mouse drives equity orders"),
     1, "rule2_hid_equity"),
    ("HID enabled on JuniorHome stock path",
     append("JuniorHome/kernel/stock/consume_research.py", "HID = 'enabled for equity trades'"),
     1, "rule2_hid_equity"),
    ("M4 NEON bench applied to x86 without rerun",
     append("goldend/bench/DAILY_AUDIT_20261226.md", "x86 host: M4 NEON 178.78 GOPS, 87.81x speedup."),
     1, "rule4_m4_on_x86"),
    ("x86 watts claimed measured",
     append("goldend/bench/DAILY_AUDIT_20261226.md", "x86 watts measured = true, 12 W."),
     1, "rule4_m4_on_x86"),
    ("a repo missing from the federation",
     remove_repo("JuniorSea"),
     2, "missing repo"),
]

# Mutations that must NOT trip the checker (negated / labelled statements).
BENIGN: List[Tuple[str, Callable[[Path], None]]] = [
    ("negated Land C kernel statement",
     append("JuniorLand/README.md", "JuniorLand is not a C kernel; it is the Python Touring engine.")),
    ("negated Home kernel tree statement",
     append("JuniorHome/docs/MUSE_ENGINE_WORKFLOW.md", "Do not treat JuniorHome as a Linux kernel tree.")),
    ("M4 figure on x86 labelled unmeasured",
     append("goldend/bench/DAILY_AUDIT_20261226.md", "M4 NEON 178.78 GOPS is unmeasured on this x86 host.")),
    ("x86 watts labelled unmeasured",
     append("goldend/bench/DAILY_AUDIT_20261226.md", "x86 watts_measured=false.")),
    ("crispy-mouse stated as not on equity path",
     append("JuniorHome/kernel/stock/consume_research.py", "# crispy-mouse is not on the equity path")),
]


def copy_federation(src: Path, dst: Path) -> None:
    for r in REPOS:
        shutil.copytree(src / r, dst / r, symlinks=False,
                        ignore=shutil.ignore_patterns(".git", "__pycache__"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--federation", type=Path, default=HERE.parents[1])
    a = ap.parse_args()
    src = a.federation.resolve()
    passed = failed = 0

    def record(ok: bool, name: str, detail: str = "") -> None:
        nonlocal passed, failed
        if ok:
            passed += 1
            print(f"ok    {name}")
        else:
            failed += 1
            print(f"FAIL  {name}: {detail}")

    with tempfile.TemporaryDirectory(prefix="muse-split-") as td:
        base = Path(td) / "base"
        base.mkdir()
        copy_federation(src, base)
        rc, out = run_check(base)
        record(rc == 0 and "PASS" in out, "canonical split passes", f"rc={rc}\n{out}")

        for i, (name, mutate, want_rc, want_rule) in enumerate(NEGATIVE):
            fed = Path(td) / f"neg{i}"
            shutil.copytree(base, fed)
            try:
                mutate(fed)
                rc, out = run_check(fed)
                record(rc == want_rc and want_rule in out, f"negative: {name}",
                       f"rc={rc} want {want_rc}, rule {want_rule!r}\n{out}")
            except Exception as e:  # mutation itself failed
                record(False, f"negative: {name}", f"mutation error: {e}")
            shutil.rmtree(fed)

        for i, (name, mutate) in enumerate(BENIGN):
            fed = Path(td) / f"ben{i}"
            shutil.copytree(base, fed)
            try:
                mutate(fed)
                rc, out = run_check(fed)
                record(rc == 0, f"benign: {name}", f"rc={rc}\n{out}")
            except Exception as e:
                record(False, f"benign: {name}", f"mutation error: {e}")
            shutil.rmtree(fed)

    print(f"test_muse_split_check: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
