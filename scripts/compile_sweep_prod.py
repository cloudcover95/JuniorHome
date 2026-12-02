#!/usr/bin/env python3
"""compile_sweep_prod.py - read-only syntax sweep of scripts/*_prod.py.

Parses every *_prod.py with ast (no import, no exec, no writes) and reports
files that fail to parse. Stdlib only. No network, no server, no model pull.
If a server is ever added it must bind 127.0.0.1. mint false. socket false.
"""
import argparse
import ast
import json
import sys
from pathlib import Path


def sweep(folder):
    bad, total = [], 0
    for p in sorted(Path(folder).glob("*_prod.py")):
        total += 1
        try:
            ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=str(p))
        except SyntaxError as e:
            bad.append({"file": p.name, "line": e.lineno, "error": e.msg})
    return total, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description="Read-only AST syntax sweep of *_prod.py files.")
    ap.add_argument("--dir", default=str(Path(__file__).resolve().parent), help="folder to sweep")
    ap.add_argument("--json", action="store_true", help="print JSON")
    a = ap.parse_args(argv)
    total, bad = sweep(a.dir)
    if a.json:
        print(json.dumps({"checked": total, "bad": bad}, indent=2))
    else:
        print("checked=%d bad=%d" % (total, len(bad)))
        for b in bad:
            print("BAD %(file)s:%(line)s %(error)s" % b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
