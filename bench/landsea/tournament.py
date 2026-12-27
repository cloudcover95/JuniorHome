#!/usr/bin/env python3
"""Land vs Sea tournament: deterministic multi-match series over versus.py.

Schedule varies sea current (0 / 0.3 / 0.6 m/s), start offsets, and capture
zone positions — 9 matches, fixed 1/60, heading-error trit controllers
(steer +1 = A = left). Aggregates wins/draws, mean scores, mean capture
ticks, co-op completions per team. Goldend goldend-osai-omega/1 only:
coordinator receipt per match (coord_tournament_match) plus a series
composite (coord_tournament_series) binding every match chain tip.
Rate 0.05, Flagstaff 6 votes, flags false, auth/db off, stdlib only.
Names: flow landsea_trit_automation, workflow osai-landsea-handoff,
server juniormce_landsea.
"""
from __future__ import annotations
import argparse
import json

try:
    from .receipts import ReceiptChain
    from .versus import VersusMatch
except ImportError:
    from receipts import ReceiptChain
    from versus import VersusMatch

CURRENTS = (0.0, 0.3, 0.6)
# (zone, land_start, sea_start) rows; starts mirrored-ish, distances vary.
LAYOUTS = (
    ((0.0, -60.0), (-20.0, 0.0), (20.0, 0.0)),
    ((-10.0, -70.0), (-30.0, 0.0), (15.0, 0.0)),
    ((10.0, -50.0), (-15.0, 0.0), (30.0, 0.0)),
)


def schedule() -> list[dict]:
    return [{"index": i, "current": current, "zone": list(zone),
             "land_start": list(land), "sea_start": list(sea)}
            for i, (current, (zone, land, sea)) in enumerate(
                (c, layout) for c in CURRENTS for layout in LAYOUTS)]


def aggregate(matches: list[dict]) -> dict:
    n = len(matches)
    agg = {"matches": n,
           "wins": {"land": 0, "sea": 0, "draw": 0},
           "coop_complete": 0}
    for team in ("land", "sea"):
        scores = [m[team]["score"] for m in matches]
        ticks = [m[team]["capture_tick"] for m in matches
                 if m[team]["capture_tick"] is not None]
        agg[team] = {
            "mean_score": round(sum(scores) / n, 4) if n else 0.0,
            "total_score": round(sum(scores), 4),
            "mean_capture_tick": round(sum(ticks) / len(ticks), 4)
            if ticks else None,
            "finishes": len(ticks),
        }
    for m in matches:
        agg["wins"][m["winner"]] += 1
        agg["coop_complete"] += bool(m["coop_complete"])
    return agg


class Tournament:
    def __init__(self):
        self.coord = ReceiptChain("coordinator")
        self.result: dict | None = None

    def run(self) -> dict:
        matches = []
        for spec in schedule():
            match = VersusMatch(zone=tuple(spec["zone"]),
                                land_start=tuple(spec["land_start"]),
                                sea_start=tuple(spec["sea_start"]),
                                sea_current=(spec["current"], 0.0))
            result = match.run()
            receipt = self.coord.emit("coord_tournament_match", {
                "index": spec["index"], "current": spec["current"],
                "zone": spec["zone"], "winner": result["winner"],
                "land_score": result["land"]["score"],
                "sea_score": result["sea"]["score"],
                "match_tip": result["chain_tip"],
                "land_tip": result["receipts"]["land"]["tip"],
                "sea_tip": result["receipts"]["sea"]["tip"],
            })
            matches.append({**spec, "winner": result["winner"],
                            "ticks": result["ticks"],
                            "coop_complete": result["coop_complete"],
                            "land": result["land"], "sea": result["sea"],
                            "match_tip": result["chain_tip"],
                            "coord_close": receipt["close"],
                            "receipts_verify": all(
                                v["verify"]
                                for v in result["receipts"].values())})
        agg = aggregate(matches)
        series = self.coord.emit("coord_tournament_series", {
            "matches": agg["matches"], "wins": agg["wins"],
            "land_mean_score": agg["land"]["mean_score"],
            "sea_mean_score": agg["sea"]["mean_score"],
            "coop_complete": agg["coop_complete"],
            "match_tips": [m["match_tip"] for m in matches],
        })
        self.result = {
            "ok": all(m["receipts_verify"] for m in matches)
                  and self.coord.verify(),
            **agg,
            "match_results": matches,
            "coordinator": {"n": len(self.coord.entries),
                            "tip": self.coord.tip,
                            "verify": self.coord.verify()},
            "series_tip": series["close"],
            "flags": {"mint": False, "socket": False, "fetch": False,
                      "model_pull": False, "ue5_launch": False,
                      "auth": False, "db": False, "bind": "127.0.0.1"},
        }
        return self.result


def run_series() -> dict:
    return Tournament().run()


def selftest() -> dict:
    result = run_series()
    again = run_series()
    result = {**result, "deterministic": result == again}
    result["ok"] = bool(result["ok"] and result["deterministic"])
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    result = selftest() if args.selftest else run_series()
    print(json.dumps(result, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
