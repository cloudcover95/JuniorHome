# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# Protocol: goldend-osai-omega/1
import http.client
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ports.ui_live_connectivity import (
    BIND_HOST,
    EXECUTION_LAYER,
    PROTOCOL_ID,
    LiveConnectivityBridge,
    assert_loopback_host,
    create_live_bridge_server,
    load_connectivity_config,
    probe_http_endpoint,
    probe_mcp_stdio_endpoint,
    render_no_js_html,
)


class _DummyHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path == "/ok":
            body = json.dumps({"ok": True, "protocol": PROTOCOL_ID, "close": "1122334455667788"}).encode("utf-8")
            self.send_response(200)
        else:
            body = json.dumps({"ok": False, "error": "boom"}).encode("utf-8")
            self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class TestUiLiveConnectivity(unittest.TestCase):
    def test_config_loads_and_loopback_veto_blocks_non_loopback(self) -> None:
        cfg = load_connectivity_config()
        self.assertEqual(cfg["protocol"], PROTOCOL_ID)
        self.assertEqual(cfg["bind_host"], BIND_HOST)
        self.assertEqual(cfg["execution_layer"], EXECUTION_LAYER)
        self.assertFalse(cfg["flags"]["mint"])
        with self.assertRaises(ValueError):
            assert_loopback_host("0.0.0.0")
        vetoed = probe_http_endpoint("bad", "192.168.1.10", 8765)
        self.assertEqual(vetoed["status"], "vetoed")
        self.assertFalse(vetoed["ok"])

    def test_http_online_degraded_and_unreachable_honest_states(self) -> None:
        srv = ThreadingHTTPServer((BIND_HOST, 0), _DummyHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            up = probe_http_endpoint("web3node", BIND_HOST, port, "/ok")
            self.assertEqual(up["status"], "online")
            self.assertTrue(up["ok"])
            self.assertEqual(up["remote_close"], "1122334455667788")

            deg = probe_http_endpoint("web3node_err", BIND_HOST, port, "/fail")
            self.assertEqual(deg["status"], "degraded")
            self.assertFalse(deg["ok"])
            self.assertEqual(deg["http_status"], 503)

            down = probe_http_endpoint("offline", BIND_HOST, 1, "/", timeout_s=0.5)
            self.assertEqual(down["status"], "unreachable")
            self.assertFalse(down["ok"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mcp_stdio_probe_online_and_failure(self) -> None:
        good_script = (
            "import json, sys\n"
            "for line in sys.stdin:\n"
            "  req = json.loads(line)\n"
            "  if req.get('method') == 'initialize':\n"
            "    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'serverInfo':{'name':'goldend'}}}))\n"
            "  elif req.get('method') == 'tools/list':\n"
            "    print(json.dumps({'jsonrpc':'2.0','id':req['id'],'result':{'tools':[{'name':'pack'},{'name':'infer'}]}}))\n"
        )
        ok_res = probe_mcp_stdio_endpoint("goldend", [sys.executable, "-c", good_script])
        self.assertEqual(ok_res["status"], "online")
        self.assertTrue(ok_res["ok"])
        self.assertEqual(ok_res["tools_count"], 2)

        bad_res = probe_mcp_stdio_endpoint("broken", [sys.executable, "-c", "import sys; sys.exit(2)"])
        self.assertEqual(bad_res["status"], "unreachable")
        self.assertFalse(bad_res["ok"])

    def test_live_bridge_server_json_and_zero_js_html(self) -> None:
        cfg = {
            "protocol": PROTOCOL_ID,
            "bind_host": BIND_HOST,
            "services": [
                {"name": "offline_svc", "transport": "http_loopback", "host": BIND_HOST, "port": 1, "path": "/", "timeout_s": 0.3, "required": True},
            ],
        }
        bridge = LiveConnectivityBridge(config=cfg)
        srv = create_live_bridge_server(bridge, host=BIND_HOST, port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            conn = http.client.HTTPConnection(BIND_HOST, port, timeout=2.0)
            conn.request("GET", "/api/connectivity/live")
            r1 = conn.getresponse()
            data = json.loads(r1.read().decode("utf-8"))
            self.assertEqual(r1.status, 200)
            self.assertEqual(data["overall_state"], "offline")
            self.assertFalse(data["required_services_ok"])
            self.assertFalse(data["mint"])

            conn.request("GET", "/")
            r2 = conn.getresponse()
            page = r2.read().decode("utf-8")
            self.assertEqual(r2.status, 200)
            self.assertNotIn("<script", page.lower())
            self.assertIn("JuniorHome Live Connectivity", page)
            conn.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
