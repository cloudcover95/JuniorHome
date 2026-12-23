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

OMEGA = config.repo("JuniorOmega") or Path("/nonexistent-sibling-repo")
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
