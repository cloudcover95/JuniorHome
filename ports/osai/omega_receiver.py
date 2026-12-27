#!/usr/bin/env python3
"""JuniorOmega gRPC face-mesh receiver, bound to 127.0.0.1 only.

Uses JuniorOmega's own core/grpc_receiver.py servicer unchanged. The repo's
serve_grpc() binds '[::]:50051' (all interfaces), so this wrapper starts the
same servicer on 127.0.0.1:50051 instead. Every mesh the repo servicer receives
is recorded to <data>/omega/last_received.json together with the result
of the repo pipeline (which currently fails; the error is recorded as-is).
Only synthetic test meshes are sent to it.

Protocol: goldend-osai-omega/1
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent import futures
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Load ports/osai/config.py by file path: JuniorOmega also has a package named "core",
# so "from core import config" would be ambiguous once JuniorOmega is on sys.path.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("osai_config", HERE / "config.py")
config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(config)

OMEGA = config.repo_or_missing("JuniorOmega")
DATA = config.data() / "omega"
PORT = config.grpc_port()

sys.path.insert(0, str(OMEGA))
os.chdir(OMEGA)

import grpc  # noqa: E402
import numpy as np  # noqa: E402
from proto import facial_pb2_grpc  # noqa: E402
from core import grpc_receiver  # noqa: E402


class RecordingServicer(grpc_receiver.FacialPayloadServicer):
    def SendFacialMesh(self, request, context):
        verts = np.array(request.vertices, dtype=np.float32).reshape(-1, 3)
        rec = {"received_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "n_vertices": int(len(verts)),
               "n_floats": len(request.vertices), "vertices": verts.tolist(),
               "peer": context.peer(), "label": "synthetic test data"}
        try:
            resp = super().SendFacialMesh(request, context)
            rec["pipeline"] = {"ok": True, "status": resp.status, "gcode_path": resp.gcode_path}
        except Exception as e:  # repo pipeline error, recorded verbatim
            rec["pipeline"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            DATA.mkdir(parents=True, exist_ok=True)
            (DATA / "last_received.json").write_text(json.dumps(rec))
            raise
        DATA.mkdir(parents=True, exist_ok=True)
        (DATA / "last_received.json").write_text(json.dumps(rec))
        return resp


def main():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    facial_pb2_grpc.add_FacialServiceServicer_to_server(RecordingServicer(), server)
    bound = server.add_insecure_port(f"127.0.0.1:{PORT}")
    if not bound:
        print(f"could not bind 127.0.0.1:{PORT}", flush=True)
        return 1
    server.start()
    print(f"[osai] JuniorOmega receiver (repo servicer) on 127.0.0.1:{PORT}", flush=True)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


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
    _signal = "ports.osai.omega_receiver JuniorOmega grpc face mesh receiver loopback protocol=goldend-osai-omega/1 rate=0.05"
    _pack = junior_absmean(text_to_fieldcore_vec(_signal))
    _note = "ports.osai.omega_receiver gaia_receipt i2s=" + _pack["i2s_hex"]
    if note:
        _note = _note + " " + str(note)
    assert len(_note) >= 12
    _flags = {k: FLAGS[k] for k in
              ("mint", "socket", "fetch", "model_pull", "ue5_launch")}
    assert all(v is False for v in _flags.values())
    return {
        "protocol": _PROTOCOL,
        "module": "ports.osai.omega_receiver",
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
