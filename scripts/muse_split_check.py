#!/usr/bin/env python3
"""muse_split_check.py - read-only check of the JuniorCloud 4-repo split.

Protocol: goldend-osai-omega/1. Pure stdlib, pure user-space, no network,
no writes, never imports or executes code from the repos it inspects.

Locks the 2026-12-26 Muse split:
  goldend     C11/NEON trit kernel (csrc/goldend_trit.c)
  JuniorLand  Python Touring domain engine (not a C kernel)
  JuniorSea   Python SeaCraft domain engine (not a C kernel)
  JuniorHome  userspace overlay on Linux 6.18 (not a Linux kernel tree)
and the invariants protocol=goldend-osai-omega/1, rate=0.05,
model_pull=false, bind=127.0.0.1, plus the four rules:
  1. do not treat JuniorHome as a Linux kernel tree
  2. do not put crispy-mouse or HID on the equity path
  3. do not call Land or Sea a C kernel
  4. do not apply M4 benches to x86 without a rerun; x86 watts unmeasured

Usage:
  python3 scripts/muse_split_check.py --federation DIR [--json]
DIR holds goldend/, JuniorLand/, JuniorSea/, JuniorHome/ (checkouts).
Default DIR: the parent of this JuniorHome checkout.
Exit 0 = aligned (warnings allowed), 1 = violation, 2 = usage/missing repo.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL = "goldend-osai-omega/1"
RATE = 0.05
BIND = "127.0.0.1"
REPOS = ("goldend", "JuniorLand", "JuniorSea", "JuniorHome")

# Reported canonical closes (Muse 2026-12-26). Informational only: a close is a
# receipt hash of one gate run, so it is reported as recorded/absent, not failed.
REPORTED_CLOSES = {
    "goldend": "efada75bbe0ad456",
    "JuniorLand": "e8705f7f2f441add",
    "JuniorSea": "bed1355761e6e676",
}

PIN_FILES = {r: ".trit/pin_core.toml" for r in REPOS}
PROTOCOL_FILES = {
    "goldend": "src/goldend/protocol.py",
    "JuniorLand": "src/juniorland/protocol.py",
    "JuniorSea": "src/juniorsea/protocol.py",
}
BIND_KEYS = ("bind", "bind_host")

LINUX_TREE_MARKERS = ("Kconfig", "Kbuild", "MAINTAINERS", "arch", "drivers",
                      "init/main.c", "kernel/sched", "mm/Makefile", "fs/Makefile")
C_SUFFIXES = (".c", ".h", ".cc", ".cpp", ".S")
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv"}
# The checker's own source and tests quote violation strings; never scan them.
SELF_FILES = {"scripts/muse_split_check.py", "scripts/test_muse_split_check.py"}
TEXT_SUFFIXES = (".py", ".md", ".toml", ".json", ".txt", ".yml", ".yaml")

C_KERNEL_RE = re.compile(r"\b(?:c|c11|neon|compiled[ -]c)[ /-]*(?:neon[ /-]+)?kernels?\b", re.I)
NEGATION_RE = re.compile(
    r"\b(?:not|never|no|nor|don't|do not|isn't|aren't)\b|[^\w]false\b|=\s*false", re.I)
KERNEL_TREE_RE = re.compile(r"\bkernel[ -](?:source[ -])?tree\b|\blinux_kernel_tree\b", re.I)
HID_TRUE_RE = re.compile(
    r"hid_on_equity[\"']?\s*[:=]\s*(?:true|True|1)\b|hid_emit[\"']?\s*[:=]\s*(?:true|True)\b")
CRISPY_RE = re.compile(r"crispy[-_ ]?mouse", re.I)
HID_WORD_RE = re.compile(r"\bhid\b", re.I)
EQUITY_PATH_RE = re.compile(r"(?:^|/)(?:kernel/(?:stock|quant)|[^/]*(?:equity|stock|broker|quant)[^/]*)(?:/|$)", re.I)
SAFE_WORD_RE = re.compile(
    r"\b(?:not|never|no|prohibit\w*|forbid\w*|blocked|off|false|probe-only|without)\b", re.I)
X86_RE = re.compile(r"\bx86(?:_64|64)?\b", re.I)
RERUN_RE = re.compile(
    r"unmeasured|not measured|needs? (?:a )?rerun|rerun|re-run|claim|external|unproven|"
    r"do not|don't|without a rerun|no(?:t)? transfer|x86 anchors", re.I)
WATT_RE = re.compile(r"\bwatts?\b", re.I)
WATT_MEASURED_RE = re.compile(
    r"watts?[_ ]measured\s*[:=]?\s*(?:true|yes)|measured\s+watts|watts\s+(?:were\s+)?measured\b", re.I)
WATT_UNMEASURED_RE = re.compile(r"unmeasured|not measured|measured\s*[:=]?\s*(?:false|no)|watts_measured\W+false", re.I)


class Report:
    def __init__(self) -> None:
        self.checks: List[Dict[str, Any]] = []

    def add(self, level: str, rule: str, where: str, detail: str) -> None:
        self.checks.append({"level": level, "rule": rule, "where": where, "detail": detail})

    def ok(self, rule: str, where: str, detail: str = "") -> None:
        self.add("ok", rule, where, detail)

    def warn(self, rule: str, where: str, detail: str) -> None:
        self.add("warn", rule, where, detail)

    def fail(self, rule: str, where: str, detail: str) -> None:
        self.add("fail", rule, where, detail)


def walk_files(root: Path):
    for p in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.is_file() and p.relative_to(root).as_posix() not in SELF_FILES:
            yield p


def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def literal_assignments(py: Path) -> Dict[str, Any]:
    """Top-level NAME = literal assignments, via ast (no import, no exec)."""
    out: Dict[str, Any] = {}
    try:
        tree = ast.parse(read_text(py))
    except SyntaxError:
        return out
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
        elif isinstance(node, ast.AnnAssign):
            target = node.target
        else:
            continue
        if isinstance(target, ast.Name) and node.value is not None:
            try:
                out[target.id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return out


def load_toml(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return tomllib.loads(read_text(p))
    except (tomllib.TOMLDecodeError, OSError):
        return None


def check_invariants(rep: Report, roots: Dict[str, Path]) -> None:
    for repo in REPOS:
        root = roots[repo]
        pin_path = root / PIN_FILES[repo]
        if not pin_path.is_file():
            rep.fail("invariants", f"{repo}/{PIN_FILES[repo]}", "pin file missing")
        else:
            pin = load_toml(pin_path)
            where = f"{repo}/{PIN_FILES[repo]}"
            if pin is None:
                rep.fail("invariants", where, "pin file is not valid TOML")
            else:
                expect = {"protocol": PROTOCOL, "rate": RATE, "model_pull": False}
                for k, v in expect.items():
                    got = pin.get(k)
                    if got != v or isinstance(got, bool) != isinstance(v, bool):
                        rep.fail("invariants", where, f"{k}={got!r}, expected {v!r}")
                    else:
                        rep.ok("invariants", where, f"{k}={got!r}")
                bind_key = next((k for k in BIND_KEYS if k in pin), None)
                if bind_key is None:
                    rep.fail("invariants", where, "no bind / bind_host key")
                elif pin[bind_key] != BIND:
                    rep.fail("invariants", where, f"{bind_key}={pin[bind_key]!r}, expected {BIND!r}")
                else:
                    rep.ok("invariants", where, f"{bind_key}={BIND!r}")
                if pin.get("hid_on_equity") is True:
                    rep.fail("rule2_hid_equity", where, "hid_on_equity=true")
        rel = PROTOCOL_FILES.get(repo)
        if rel:
            pf = root / rel
            if not pf.is_file():
                rep.fail("invariants", f"{repo}/{rel}", "protocol module missing")
                continue
            vals = literal_assignments(pf)
            where = f"{repo}/{rel}"
            for k, v in (("PROTOCOL_ID", PROTOCOL), ("RATE", RATE), ("BIND_HOST", BIND)):
                got = vals.get(k)
                if got != v:
                    rep.fail("invariants", where, f"{k}={got!r}, expected {v!r}")
                else:
                    rep.ok("invariants", where, f"{k}={got!r}")
            flags = vals.get("FLAGS")
            if not isinstance(flags, dict) or flags.get("model_pull") is not False:
                rep.fail("invariants", where, f"FLAGS.model_pull={None if not isinstance(flags, dict) else flags.get('model_pull')!r}, expected False")
            else:
                rep.ok("invariants", where, "FLAGS.model_pull=False")
            if isinstance(flags, dict) and flags.get("hid_on_equity") is True:
                rep.fail("rule2_hid_equity", where, "FLAGS.hid_on_equity=True")


def check_split(rep: Report, roots: Dict[str, Path]) -> None:
    g = roots["goldend"]
    ck = g / "csrc" / "goldend_trit.c"
    if ck.is_file() and "C11" in read_text(ck):
        rep.ok("split_goldend_c_kernel", "goldend/csrc/goldend_trit.c", "C11 trit kernel present")
    else:
        rep.fail("split_goldend_c_kernel", "goldend/csrc/goldend_trit.c", "C11 trit kernel missing")

    for repo, engine, word in (("JuniorLand", "src/juniorland/touring_sim.py", "Touring"),
                               ("JuniorSea", "src/juniorsea/seacraft_sim.py", "SeaCraft")):
        root = roots[repo]
        c_files = [str(p.relative_to(root)) for p in walk_files(root) if p.suffix in C_SUFFIXES]
        if c_files:
            rep.fail("rule3_land_sea_c_kernel", repo, f"C sources present in Python domain repo: {c_files[:5]}")
        else:
            rep.ok("rule3_land_sea_c_kernel", repo, "no C sources")
        ep = root / engine
        if ep.is_file() and word in read_text(ep):
            rep.ok("split_domain_engine", f"{repo}/{engine}", f"Python {word} engine present")
        else:
            rep.fail("split_domain_engine", f"{repo}/{engine}", f"Python {word} engine missing")
        for p in walk_files(root):
            if p.suffix not in TEXT_SUFFIXES:
                continue
            for n, line in enumerate(read_text(p).splitlines(), 1):
                if C_KERNEL_RE.search(line) and not NEGATION_RE.search(line):
                    rep.fail("rule3_land_sea_c_kernel", f"{repo}/{p.relative_to(root)}:{n}",
                             f"{repo} described as a C kernel: {line.strip()[:140]}")

    h = roots["JuniorHome"]
    markers = [m for m in LINUX_TREE_MARKERS if (h / m).exists()]
    if markers:
        rep.fail("rule1_home_kernel_tree", "JuniorHome", f"Linux kernel tree markers present: {markers}")
    else:
        rep.ok("rule1_home_kernel_tree", "JuniorHome", "no Linux kernel tree markers")
    readme = read_text(h / "README.md")
    if re.search(r"userspace overlay|user-space overlay|userspace overlays", readme, re.I):
        rep.ok("split_home_userspace", "JuniorHome/README.md", "described as userspace overlay")
    else:
        rep.fail("split_home_userspace", "JuniorHome/README.md", "README does not describe a userspace overlay")
    for p in walk_files(h):
        if p.suffix not in TEXT_SUFFIXES or p.name.startswith("advance_"):
            continue
        for n, line in enumerate(read_text(p).splitlines(), 1):
            if not KERNEL_TREE_RE.search(line):
                continue
            if re.search(r"linux_kernel_tree\"?\s*[:=]\s*(?:true|True)", line):
                rep.fail("rule1_home_kernel_tree", f"JuniorHome/{p.relative_to(h)}:{n}", line.strip()[:140])
            elif "JuniorHome" in line and not NEGATION_RE.search(line) and not re.search(r"claims?,? not results", line, re.I):
                rep.fail("rule1_home_kernel_tree", f"JuniorHome/{p.relative_to(h)}:{n}",
                         f"JuniorHome described as a kernel tree: {line.strip()[:140]}")


def check_hid_equity(rep: Report, roots: Dict[str, Path]) -> None:
    hits = 0
    for repo in REPOS:
        root = roots[repo]
        for p in walk_files(root):
            if p.suffix not in TEXT_SUFFIXES:
                continue
            rel = str(p.relative_to(root))
            text = read_text(p)
            for n, line in enumerate(text.splitlines(), 1):
                if HID_TRUE_RE.search(line):
                    hits += 1
                    rep.fail("rule2_hid_equity", f"{repo}/{rel}:{n}", f"HID enabled: {line.strip()[:140]}")
            if EQUITY_PATH_RE.search(rel) and p.suffix in (".py", ".toml", ".json"):
                for n, line in enumerate(text.splitlines(), 1):
                    if (CRISPY_RE.search(line) or HID_WORD_RE.search(line)) and not SAFE_WORD_RE.search(line):
                        hits += 1
                        rep.fail("rule2_hid_equity", f"{repo}/{rel}:{n}",
                                 f"crispy-mouse/HID referenced on equity path: {line.strip()[:140]}")
    if hits == 0:
        rep.ok("rule2_hid_equity", "all repos", "no crispy-mouse/HID on the equity path")


BENCH_FIG_RE = re.compile(
    r"87\.81|178\.78|23,?471|\b\d[\d,]*(?:\.\d+)?\s*(?:ternary\s+)?(?:GOPS|tok/s|tokens/s|ms|speedup)\b|"
    r"\b\d+(?:\.\d+)?x\s+(?:vs\s+)?(?:T0|speedup)", re.I)
M4_RE = re.compile(r"\bM4\b|\bNEON\b", re.I)
SEGMENT_SPLIT_RE = re.compile(r"\||(?<=[.;])\s+|\)")


def check_bench_host(rep: Report, roots: Dict[str, Path]) -> None:
    """Rule 4. Tables in these repos are often flattened onto one line, so each
    line is split into segments (table cells / sentences) and a segment is judged
    on its own: an x86 segment that quotes an M4/NEON bench figure must say it is
    unmeasured, a claim, or needs a rerun; an x86 segment must not claim watts."""
    hits = 0
    for repo in REPOS:
        root = roots[repo]
        for p in walk_files(root):
            if p.suffix not in (".md", ".json", ".toml") or p.name.startswith("advance_"):
                continue
            rel = str(p.relative_to(root))
            for n, line in enumerate(read_text(p).splitlines(), 1):
                if not X86_RE.search(line):
                    continue
                for seg in SEGMENT_SPLIT_RE.split(line):
                    if not X86_RE.search(seg):
                        continue
                    if M4_RE.search(seg) and BENCH_FIG_RE.search(seg) and not RERUN_RE.search(seg):
                        hits += 1
                        rep.fail("rule4_m4_on_x86", f"{repo}/{rel}:{n}",
                                 f"M4/NEON bench figure on x86 without rerun label: {seg.strip()[:140]}")
                    if WATT_RE.search(seg) and WATT_MEASURED_RE.search(seg) and not WATT_UNMEASURED_RE.search(seg):
                        hits += 1
                        rep.fail("rule4_m4_on_x86", f"{repo}/{rel}:{n}",
                                 f"x86 watts claimed measured: {seg.strip()[:140]}")
    if hits == 0:
        rep.ok("rule4_m4_on_x86", "all repos", "no M4 bench applied to x86 without rerun; no x86 watts claimed")


def advisory(rep: Report, roots: Dict[str, Path]) -> None:
    """Non-failing drift notes."""
    for repo in ("goldend", "JuniorHome"):
        root = roots[repo]
        for p in walk_files(root):
            if p.suffix not in (".md", ".py") or p.name.startswith("advance_"):
                continue
            rel = str(p.relative_to(root))
            if "landsea" not in rel.lower() and "landsea" not in read_text(p)[:4000].lower():
                continue
            for n, line in enumerate(read_text(p).splitlines(), 1):
                if C_KERNEL_RE.search(line) and not NEGATION_RE.search(line) and "trit_mcp" not in line:
                    rep.warn("rule3_advisory", f"{repo}/{rel}:{n}",
                             f"Land/Sea C accelerator wording: {line.strip()[:120]}")
    for repo, key in (("JuniorLand", "LAND_RUNTIME_BRIDGE"), ("JuniorSea", "SEA_RUNTIME_BRIDGE")):
        for p in walk_files(roots[repo]):
            if p.suffix == ".py" and "linux_kernel_target" in read_text(p):
                n = next(i for i, l in enumerate(read_text(p).splitlines(), 1) if "linux_kernel_target" in l)
                rep.warn("rule1_advisory", f"{repo}/{p.relative_to(roots[repo])}:{n}",
                         "key named 'linux_kernel_target' points at goldend userspace C library")
    for repo, close in REPORTED_CLOSES.items():
        found = any(close in read_text(p) for p in walk_files(roots[repo]) if p.suffix in TEXT_SUFFIXES)
        rep.add("info", "reported_close", repo,
                f"close {close} {'recorded in repo text' if found else 'not recorded in repo text'}")


def run(federation: Path) -> Dict[str, Any]:
    rep = Report()
    roots = {r: federation / r for r in REPOS}
    missing = [r for r in REPOS if not roots[r].is_dir()]
    if missing:
        return {"ok": False, "exit": 2, "error": f"missing repo dirs under {federation}: {missing}"}
    check_invariants(rep, roots)
    check_split(rep, roots)
    check_hid_equity(rep, roots)
    check_bench_host(rep, roots)
    advisory(rep, roots)
    fails = [c for c in rep.checks if c["level"] == "fail"]
    warns = [c for c in rep.checks if c["level"] == "warn"]
    return {
        "ok": not fails,
        "exit": 1 if fails else 0,
        "protocol": PROTOCOL,
        "rate": RATE,
        "model_pull": False,
        "bind": BIND,
        "boundary": "user-space",
        "passed": sum(c["level"] == "ok" for c in rep.checks),
        "failed": len(fails),
        "warnings": len(warns),
        "checks": rep.checks,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--federation", type=Path,
                    default=Path(__file__).resolve().parents[2],
                    help="directory containing goldend/ JuniorLand/ JuniorSea/ JuniorHome/")
    ap.add_argument("--json", action="store_true", help="print full JSON report")
    a = ap.parse_args(argv)
    res = run(a.federation.resolve())
    if a.json or "error" in res:
        print(json.dumps(res, indent=2))
        return int(res["exit"])
    for c in res["checks"]:
        if c["level"] != "ok":
            print(f"{c['level'].upper():4} {c['rule']:26} {c['where']}: {c['detail']}")
    print(f"muse_split_check: {'PASS' if res['ok'] else 'FAIL'} "
          f"passed={res['passed']} failed={res['failed']} warnings={res['warnings']}")
    return int(res["exit"])


if __name__ == "__main__":
    sys.exit(main())
