# SPDX-License-Identifier: MIT
"""tritpack CLI: pack / unpack / verify / quantize / score / bench. Stdlib only."""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
from .engine import (FORMATS, VERSION, compile_container, junior_absmean,
                     pack, parse_container, scan, score, verify_container)

def _read_values(path):
    text = Path(path).read_text().strip()
    if text.startswith("["):
        data = json.loads(text)
        if isinstance(data, dict): data = data.get("trits") or data.get("values")
        return data
    return [float(x) if any(c in x for c in ".eE") else int(x)
            for x in text.replace(",", " ").split()]

def _as_trits(values):
    if all(isinstance(v, int) and not isinstance(v, bool) and v in (-1, 0, 1) for v in values):
        return list(values), None
    q = junior_absmean(values)
    return q["trits"], q["scale"]

def main(argv=None):
    ap = argparse.ArgumentParser(prog="tritpack",
        description="Standalone trit-pack compiler engine (zero deps)")
    ap.add_argument("--version", action="version", version=f"tritpack {VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack", help="compile trits/floats (JSON list or whitespace) to .tpk")
    p.add_argument("input"); p.add_argument("-o", "--output", required=True)
    p.add_argument("--format", default="auto", choices=("auto",) + FORMATS)
    p.add_argument("--use-case", default="cold", choices=("cold", "hot"))
    p.add_argument("--prev", default=None, choices=("base243", "bitcos"))

    p = sub.add_parser("unpack", help=".tpk -> JSON trits")
    p.add_argument("input"); p.add_argument("-o", "--output")

    p = sub.add_parser("verify", help="verify .tpk hash + roundtrip")
    p.add_argument("input")

    p = sub.add_parser("quantize", help="floats -> junior_absmean trits JSON")
    p.add_argument("input")

    p = sub.add_parser("score", help="score two trit vectors: key=11*dot-9*ham")
    p.add_argument("a"); p.add_argument("b"); p.add_argument("--gate", type=int, default=-320)

    p = sub.add_parser("audit", help="registry28/wire/wildcard release audit (read-only)")
    p.add_argument("root", nargs="?", default=".")
    p.add_argument("--expected", default="JuniorHome,goldend")

    p = sub.add_parser("bench", help="deterministic pack/scan bench (synthetic, labelled)")
    p.add_argument("--n", type=int, default=100000); p.add_argument("--dim", type=int, default=64)
    p.add_argument("--rows", type=int, default=5445); p.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "pack":
            values = _read_values(args.input)
            trits, scale = _as_trits(values)
            blob, header = compile_container(trits, args.format, args.prev,
                                             args.use_case, scale,
                                             "floats" if scale is not None else "trits")
            Path(args.output).write_bytes(blob)
            print(json.dumps({**header, "output": args.output,
                              "container_bytes": len(blob)}, indent=2))
        elif args.cmd == "unpack":
            header, trits = parse_container(Path(args.input).read_bytes())
            out = json.dumps({"header": header, "trits": trits})
            if args.output: Path(args.output).write_text(out + "\n")
            else: print(out)
        elif args.cmd == "verify":
            print(json.dumps(verify_container(Path(args.input).read_bytes()), indent=2))
        elif args.cmd == "quantize":
            print(json.dumps(junior_absmean(_read_values(args.input)), indent=2))
        elif args.cmd == "score":
            a, _ = _as_trits(_read_values(args.a)); b, _ = _as_trits(_read_values(args.b))
            print(json.dumps(score(a, b, args.gate), indent=2))
        elif args.cmd == "audit":
            from .audit import audit_workspace
            res = audit_workspace(args.root,
                                  tuple(x for x in args.expected.split(",") if x))
            print(json.dumps(res, indent=2))
            return 0 if res["ok"] else 1
        elif args.cmd == "bench":
            rng = random.Random(args.seed)
            trits = [rng.choice((-1, 0, 0, 1)) for _ in range(args.n)]
            res = {}
            for fmt in FORMATS:
                t0 = time.perf_counter(); p = pack(trits, fmt); dt = time.perf_counter() - t0
                res[fmt] = {"bytes": p["bytes"], "actual_bpw": p["actual_bpw"],
                            "pack_s": round(dt, 6)}
            rows = [[rng.choice((-1, 0, 1)) for _ in range(args.dim)] for _ in range(args.rows)]
            t0 = time.perf_counter(); s = scan(rows[0], rows); dt = time.perf_counter() - t0
            print(json.dumps({"synthetic": True, "seed": args.seed, "n": args.n,
                              "zero_fraction": round(trits.count(0) / max(1, len(trits)), 4),
                              "formats": res,
                              "scan": {"rows": args.rows, "dim": args.dim,
                                       "hits": len(s["hits"]), "pruned": s["pruned"],
                                       "scan_s": round(dt, 6)}}, indent=2))
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"tritpack: error: {e}", file=sys.stderr); return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
