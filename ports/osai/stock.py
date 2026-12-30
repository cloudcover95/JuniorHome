"""JuniorStock paper research adapter. Read-only research math from the repo.

No broker, no orders, no daemon, no swarm. The price series is generated here
with a fixed seed and is always labelled SIMULATED. Indicators and risk stats
are computed by JuniorStock's own stdlib modules.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

from . import config


def _stock():
    return config.repo_or_missing("JuniorStock")


def simulated_series(n: int = 120, seed: int = 20261223, start: float = 100.0):
    rng = random.Random(seed)
    closes, highs, lows = [], [], []
    p = start
    for i in range(n):
        p = max(1.0, p * (1 + 0.0008 + rng.gauss(0, 0.015)) + 1.2 * math.sin(i / 9.0) * 0.3)
        c = round(p, 4)
        closes.append(c)
        highs.append(round(c + abs(rng.gauss(0, 0.6)), 4))
        lows.append(round(c - abs(rng.gauss(0, 0.6)), 4))
    return {"closes": closes, "highs": highs, "lows": lows, "seed": seed}


WORKER_SRC = r"""
import sys, json
sys.path.insert(0, %r)
d = json.loads(sys.stdin.read())
c, h, l = d["closes"], d["highs"], d["lows"]
from quant.forecasting import (trit_rsi_commit as rsi, trit_macd_commit as macd, trit_bollinger_commit as boll,
    trit_roc_commit as roc, trit_cci_commit as cci, trit_stoch_commit as stoch, trit_williams_commit as will,
    trit_aroon_commit as aroon, trit_breakout_commit as brk, trit_crossover_commit as cross, trit_side_commit as side)
from risk import winsor_quant_error as w
out = {"indicators": {}, "errors": {}}
def put(name, fn, source):
    try:
        v = fn()
        out["indicators"][name] = dict(v, source=source)
    except Exception as e:
        out["errors"][name] = type(e).__name__ + ": " + str(e)[:200]
def off(vals):
    return len(c) - len(vals)
put("RSI(14)", lambda: {"values": rsi.rsi(c), "trits": rsi.rsi_trits(c), "offset": off(rsi.rsi(c)), "commit": rsi.rsi_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_rsi_commit.py")
put("MACD histogram", lambda: {"values": macd.macd_hist(c), "trits": macd.macd_trits(c), "offset": off(macd.macd_hist(c)), "commit": macd.macd_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_macd_commit.py")
put("Bollinger pct_b", lambda: {"values": boll.percent_b(c), "trits": boll.bollinger_trits(c), "offset": off(boll.percent_b(c)), "commit": boll.bollinger_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_bollinger_commit.py")
put("ROC(5) pct", lambda: {"values": roc.roc(c), "trits": roc.roc_trits(c), "offset": off(roc.roc(c)), "commit": roc.roc_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_roc_commit.py")
put("CCI(5)", lambda: {"values": cci.cci(c), "trits": cci.cci_trits(c), "offset": off(cci.cci(c)), "commit": cci.cci_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_cci_commit.py")
put("Stochastic pctK", lambda: {"values": stoch.stoch_k(h, l, c), "trits": stoch.stoch_trits(h, l, c), "offset": off(stoch.stoch_k(h, l, c)), "commit": stoch.stoch_commit(h, l, c, "SIMULATED")["commit"]}, "quant/forecasting/trit_stoch_commit.py")
put("Williams pctR", lambda: {"values": will.williams_r(h, l, c), "trits": will.williams_trits(h, l, c), "offset": off(will.williams_r(h, l, c)), "commit": will.williams_commit(h, l, c, "SIMULATED")["commit"]}, "quant/forecasting/trit_williams_commit.py")
put("Aroon oscillator", lambda: {"values": aroon.aroon_osc(c), "trits": aroon.aroon_trits(c), "offset": off(aroon.aroon_osc(c)), "commit": aroon.aroon_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_aroon_commit.py")
put("Breakout trits", lambda: {"values": [], "trits": brk.breakout_trits(c), "offset": off(brk.breakout_trits(c)), "commit": brk.breakout_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_breakout_commit.py")
put("Crossover trits", lambda: {"values": [], "trits": cross.crossover_trits(c), "offset": off(cross.crossover_trits(c)), "commit": cross.crossover_commit(c, "SIMULATED")["commit"]}, "quant/forecasting/trit_crossover_commit.py")
put("Price-direction trits", lambda: {"values": [], "trits": side.price_trits(c), "offset": off(side.price_trits(c)), "commit": side.side_commit("0" * 16, side.pack(side.price_trits(c)), "SIMULATED")}, "quant/forecasting/trit_side_commit.py")
try:
    rets = w.returns(c)
    eb = w.error_bound(rets)
    out["risk"] = {"returns": rets, "winsor_clipped_returns": w.winsor_clip(rets), "error_bound": eb,
                   "source": "risk/winsor_quant_error.py returns / winsor_clip / error_bound"}
except Exception as e:
    out["errors"]["winsor"] = type(e).__name__ + ": " + str(e)[:200]
print(json.dumps(out, default=str))
"""


def _worker():
    return WORKER_SRC % str(_stock())


MISSING = "sibling repo JuniorStock not found; set JH_REPOS or place it next to JuniorHome"


def research(n: int = 120, seed: int = 20261223):
    if config.repo("JuniorStock") is None:
        s = simulated_series(max(30, min(int(n), 1000)), seed)
        return {"protocol": config.PROTOCOL, "label": "SIMULATED", "prices": s, "indicators": {},
                "risk": {}, "errors": {"JuniorStock": MISSING}, "known_problems": [],
                "data_note": "SIMULATED price series; JuniorStock indicators unavailable", "mode": "paper research only: no broker, no orders, no daemon"}
    n = max(30, min(int(n), 1000))
    s = simulated_series(n, seed)
    try:
        p = subprocess.run([sys.executable, "-c", _worker()], cwd=str(_stock()), env=config.env(), input=json.dumps(s),
                           capture_output=True, text=True, timeout=60)
        d = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        d = {"errors": {"worker": f"{type(e).__name__}: {e}"}}
    d["protocol"] = config.PROTOCOL
    d["prices"] = s
    d["label"] = "SIMULATED"
    d["data_note"] = (f"SIMULATED price series: generated by this module with a fixed seed ({seed}), "
                      "not market data. Indicators, trits, commits and winsor stats are computed by JuniorStock's own code.")
    d["mode"] = "paper research only: no broker, no orders, no daemon"
    d["known_problems"] = known_problems()
    return d


def _tail(r):
    return (r.stderr.strip().splitlines() or [""])[-1][:200]


def known_problems():
    if config.repo("JuniorStock") is None:
        return [{"item": "JuniorStock", "status": "missing", "detail": MISSING}]
    out = []
    f = _stock() / "agents/safety_sovereign_long_horizon_agent.py"
    r = subprocess.run([sys.executable, "-m", "py_compile", str(f)], capture_output=True, text=True, env=config.env())
    out.append({"item": "agents/safety_sovereign_long_horizon_agent.py", "status": "broken" if r.returncode else "compiles", "detail": _tail(r)})
    p = _stock() / "examples/portfolio_run.py"
    txt = p.read_text(errors="ignore").strip() if p.exists() else "missing"
    out.append({"item": "examples/portfolio_run.py", "status": "placeholder" if len(txt) < 40 else "present", "detail": f"{len(txt)} bytes: {txt[:40]!r}"})
    out.append({"item": "run_swarm_daemon.py", "status": "not run", "detail": "uses np.random data; daemon excluded by paper-only limits"})
    hits = subprocess.run(["grep", "-rliE", "robinhood", str(_stock()), "--exclude-dir=.git"], capture_output=True, text=True).stdout.split()
    out.append({"item": "robinhood_adapter", "status": "not present in this copy" if not hits else "present",
                "detail": ", ".join(h.replace(str(_stock()) + "/", "") for h in hits[:5]) or "no file mentions robinhood"})
    r = subprocess.run([sys.executable, "-c", "import src.juniorstock.engines.swarm.backtest_engine"], cwd=str(_stock()), capture_output=True, text=True, env=config.env())
    out.append({"item": "src/juniorstock/engines/swarm/backtest_engine.py", "status": "broken" if r.returncode else "imports", "detail": _tail(r)})
    r = subprocess.run([sys.executable, "-c", "import quant.forecasting.ternary_ar"], cwd=str(_stock()), capture_output=True, text=True, env=config.env())
    out.append({"item": "quant/forecasting/ternary_ar.py", "status": "needs MLX" if "mlx" in r.stderr else ("imports" if r.returncode == 0 else "broken"), "detail": _tail(r)})
    return out


# --- Additive canonical bridge (goldend-osai-omega/1) -----------------------
# Hash-seal receipt only: mint/socket/fetch/model_pull/ue5_launch stay False,
# rate 0.05, loopback doctrine unchanged, no network, no ledger write.

def gaia_receipt(note=None, prev="0" * 16):
    """Deterministic Goldend receipt for this module via brain.gaia_bus.

    text_to_fieldcore_vec -> junior_absmean (Winsor-P95 I2_S pack) ->
    canonical_close(prev, pack_hex, structured note). prev defaults to the
    genesis tip "0" * 16; the structured note is always >= 12 chars.
    """
    import sys
    from pathlib import Path as _Path

    try:
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    except ImportError:  # direct-script use: repo root not yet on sys.path
        _root = str(_Path(__file__).resolve().parents[2])
        if _root not in sys.path:
            sys.path.insert(0, _root)
        from brain.gaia_bus import (
            BIND_HOST, FLAGS, PROTOCOL as _PROTOCOL, RATE,
            canonical_close, junior_absmean, text_to_fieldcore_vec,
        )
    assert _PROTOCOL == "goldend-osai-omega/1" and RATE == 0.05
    assert BIND_HOST == "127.0.0.1"
    _signal = "ports.osai.stock JuniorStock paper research simulated series protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.stock gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.stock",
        "rate": RATE,
        "bind_host": BIND_HOST,
        "flags": _flags,
        "prev": prev,
        "note": _note,
        "pack": {"i2s_hex": _pack["i2s_hex"], "scale": _pack["scale"],
                 "energy": _pack["energy"], "active": _pack["active"],
                 "n": _pack["n"], "tier": _pack["tier"]},
        "pack_hex": _pack["i2s_hex"],
        "close": canonical_close(prev, _pack["i2s_hex"], _note),
    }


if __name__ == "__main__" and "--selftest" in __import__("sys").argv:
    import json as _json
    print(_json.dumps({"ok": True, **gaia_receipt()}, indent=2, default=str))
