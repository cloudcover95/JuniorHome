#!/usr/bin/env python3
"""host_literal_audit_prod.py - read-only audit of bind addresses in scripts/*_prod.py.

Flags any 0.0.0.0 / "" host literal and lists 127.0.0.1 binds. Stdlib only.
Never opens a socket; only reads files. Guards: mint false, socket false.
"""
import argparse
import hashlib
import json
import pathlib
import re
import sys

BAD = re.compile(r"""(0\.0\.0\.0|bind\(\s*\(\s*['"]{2})""")
GOOD = re.compile(r"127\.0\.0\.1")
HOST = "127.0.0.1"
RATE = 0.05


def scan(root):
    out = []
    for p in sorted(pathlib.Path(root).glob("*_prod.py")):
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        bad = [i + 1 for i, l in enumerate(txt.splitlines())
               if BAD.search(l) and not l.lstrip().startswith("#")]
        out.append({"file": p.name, "loopback": bool(GOOD.search(txt)), "bad_lines": bad})
    return out


def close(prev, pack, text):
    return hashlib.sha256((prev + pack + text).encode()).hexdigest()[:16]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only bind-address audit of *_prod.py files.")
    ap.add_argument("--root", default=".", help="directory holding *_prod.py (default .)")
    ap.add_argument("--json", action="store_true", help="emit JSON")
    ap.add_argument("--selftest", action="store_true", help="run built-in check")
    a = ap.parse_args(argv)
    if a.selftest:
        assert BAD.search('s.bind(("0.0.0.0", 1))') and not BAD.search('s.bind(("127.0.0.1", 1))')
        assert len(close("a", "b", "c")) == 16
        print("selftest ok host=%s rate=%s" % (HOST, RATE))
        return 0
    rows = scan(a.root)
    flagged = [r for r in rows if r["bad_lines"]]
    if a.json:
        print(json.dumps({"files": len(rows), "flagged": flagged}, indent=1))
    else:
        print("files=%d flagged=%d" % (len(rows), len(flagged)))
        for r in flagged:
            print("  %s lines %s" % (r["file"], r["bad_lines"]))
    return 1 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())
