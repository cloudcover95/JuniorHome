# SPDX-License-Identifier: MIT
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import rails  # noqa: E402


def test_demo_ok():
    r = rails.plan(rails.DEMO)
    assert r["ok"] and r["pd_total_mw"] == 25000
    assert r["within_envelope"] and rails.verify(r)


def test_bare_mce_refused():
    try:
        rails.strand("mce")
        assert False
    except ValueError:
        pass
    assert rails.strand("mce:temporals") == "temporals"


def test_level_deny():
    lk = {"name": "x", "board": "pi5", "rail": "gpio",
          "strand": "actives", "pin": 4, "trit": 1,
          "peer_mv": 5000, "gnd": True}
    assert rails.plan([lk])["links"][0]["deny"] == ["level_ok"]
    lk["level_shift"] = True
    assert rails.plan([lk])["ok"]


def test_strand_mix_deny():
    lk = {"name": "x", "board": "pico", "rail": "pwm",
          "strand": "actives", "ch": 1, "gnd": True}
    assert "strand_ok" in rails.plan([lk])["links"][0]["deny"]


def test_conflicts():
    a = {"name": "a", "board": "pi5", "rail": "i2c",
         "strand": "temporals", "addr": 0x68,
         "clock_hz": 100000, "gnd": True}
    b = dict(a, name="b")
    r = rails.plan([a, b])
    assert not r["ok"] and r["conflicts"][0]["kind"] == "i2c_addr"


def test_pd_envelope():
    lk = {"name": "p", "board": "pi5", "rail": "usbc",
          "strand": "actives", "pd_mv": 20000, "pd_ma": 3000}
    r = rails.plan([lk])
    assert r["pd_total_mw"] == 60000 and not r["within_envelope"]
    assert not r["ok"]


def test_tamper_and_sealed():
    r = rails.plan(rails.DEMO)
    t = copy.deepcopy(r)
    t["pd_total_mw"] = 0
    assert not rails.verify(t)
    assert r["wired"] is False and not any(r["flags"].values())
    assert rails.TRIT_GPIO[0] == "hi_z"


if __name__ == "__main__":
    for n, f in sorted(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)
