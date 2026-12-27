# SPDX-License-Identifier: MIT
# Protocol: goldend-osai-omega/1
"""Tests for brain/model_sideload_gate.py and brain/ollama_local_bridge.py.

Offline only: synthetic GGUF headers in temp dirs, mock Ollama transport,
no live daemon, no model download.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from brain import model_sideload_gate as gate  # noqa: E402
from brain import ollama_local_bridge as bridge  # noqa: E402

D64 = hashlib.sha256(b"synthetic-local-gguf").hexdigest()


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _s(k.encode()) + struct.pack("<I", 8) + _s(v.encode())


def _kv_u32(k: str, v: int) -> bytes:
    return _s(k.encode()) + struct.pack("<II", 4, v)


def build_gguf(version: int = 3, magic: bytes = b"GGUF", arch: str = "qwen2",
               file_type: int = 15, tensor_count: int = 2, extra_kv: bytes = b"",
               extra_kv_count: int = 0, trailing: bytes = b"") -> bytes:
    kvs = _kv_str("general.architecture", arch) + _kv_u32("general.file_type", file_type) + extra_kv
    head = magic + struct.pack("<I", version) + struct.pack("<Q", tensor_count) + struct.pack("<Q", 2 + extra_kv_count)
    return head + kvs + trailing


class PathHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        base = Path(self._td.name)
        self.stage = base / "staging"
        self.stage.mkdir()
        self.outside = base / "outside"
        self.outside.mkdir()
        (self.outside / "secret.gguf").write_bytes(build_gguf())
        (self.stage / "model.gguf").write_bytes(build_gguf())

    def tearDown(self) -> None:
        self._td.cleanup()

    def _rej(self, path, rule=None):
        r = gate.validate_quarantine_path(path, self.stage)
        self.assertFalse(r["ok"], r)
        for k in ("ok", "reason", "resolved_path", "staging_root", "rejected_rule"):
            self.assertIn(k, r)
        if rule:
            self.assertEqual(r["rejected_rule"], rule, r)
        return r

    def test_valid_file_inside_staging_passes(self) -> None:
        r = gate.validate_quarantine_path("model.gguf", self.stage)
        self.assertTrue(r["ok"], r)
        self.assertIsNone(r["rejected_rule"])
        self.assertEqual(r["resolved_path"], os.path.realpath(self.stage / "model.gguf"))

    def test_reject_01_legal(self) -> None:
        (self.stage / "01_Legal").mkdir()
        (self.stage / "01_Legal" / "a.gguf").write_bytes(build_gguf())
        self._rej("01_Legal/a.gguf", "forbidden_directory")
        self._rej("01_legal/a.gguf", "forbidden_directory")

    def test_reject_02_assets(self) -> None:
        (self.stage / "02_Assets").mkdir()
        (self.stage / "02_Assets" / "a.gguf").write_bytes(build_gguf())
        self._rej(str(self.stage / "02_Assets" / "a.gguf"), "forbidden_directory")
        self._rej("sub/02_ASSETS/a.gguf", "forbidden_directory")

    def test_reject_juniorsolana(self) -> None:
        self._rej("JuniorSolana/model.gguf", "forbidden_directory")
        self._rej("x/juniorsolana-fork/model.gguf", "forbidden_directory")

    def test_reject_remote_urls(self) -> None:
        for u in ("http://example.com/m.gguf", "https://example.com/m.gguf",
                  "ftp://example.com/m.gguf", "s3://bucket/m.gguf",
                  "hf.co/org/model", "huggingface.co/org/model/resolve/main/m.gguf",
                  "HTTPS://HF.CO/x"):
            self._rej(u, "remote_url")

    def test_reject_symlink_escape(self) -> None:
        link = self.stage / "escape.gguf"
        link.symlink_to(self.outside / "secret.gguf")
        r = self._rej("escape.gguf", "escapes_staging_root")
        self.assertTrue(r["is_symlink"])
        dlink = self.stage / "outdir"
        dlink.symlink_to(self.outside, target_is_directory=True)
        self._rej("outdir/secret.gguf", "escapes_staging_root")

    def test_reject_dotdot_traversal(self) -> None:
        self._rej("../outside/secret.gguf", "escapes_staging_root")
        self._rej(str(self.outside / "secret.gguf"), "escapes_staging_root")

    def test_symlink_to_forbidden_dir_inside_stage_rejected_by_realpath(self) -> None:
        (self.stage / "01_Legal").mkdir()
        (self.stage / "01_Legal" / "a.gguf").write_bytes(build_gguf())
        (self.stage / "alias").symlink_to(self.stage / "01_Legal", target_is_directory=True)
        self._rej("alias/a.gguf", "forbidden_directory")

    def test_internal_symlink_allowed(self) -> None:
        (self.stage / "inner.gguf").symlink_to(self.stage / "model.gguf")
        self.assertTrue(gate.validate_quarantine_path("inner.gguf", self.stage)["ok"])


class GgufHeaderProbeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.d = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _write(self, name: str, data: bytes) -> Path:
        p = self.d / name
        p.write_bytes(data)
        return p

    def test_synthetic_minimal_gguf_v3(self) -> None:
        # Extra KV types exercise arrays and 64-bit values; trailing dummy bytes
        # stand in for the tensor info table + tensor payload.
        extra = _s(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + _s(b"a") + _s(b"b") + _s(b"c")
        extra += _s(b"general.parameter_count") + struct.pack("<IQ", 10, 123456)
        extra += _s(b"general.quantized") + struct.pack("<I?", 7, True)
        trailing = b"TENSORINFO" + bytes(range(256)) * 64
        p = self._write("mini.gguf", build_gguf(extra_kv=extra, extra_kv_count=3, trailing=trailing))
        r = gate.probe_gguf_v3_header(p)
        self.assertEqual(r["status"], "ok", r)
        self.assertTrue(r["magic_ok"])
        self.assertEqual(r["gguf_version"], 3)
        self.assertEqual(r["tensor_count"], 2)
        self.assertEqual(r["metadata_kv_count"], 5)
        self.assertEqual(r["architecture"], "qwen2")
        self.assertEqual(r["file_type"], 15)
        self.assertEqual(r["quantization"], "Q4_K_M")
        self.assertFalse(r["tensor_payload_read"])
        self.assertFalse(r["mmap_used"])
        self.assertEqual(r["header_bytes_read"], r["kv_section_end_offset"])
        self.assertEqual(r["header_bytes_read"], p.stat().st_size - len(trailing))
        self.assertLess(r["header_bytes_read"], r["file_bytes"])

    def test_probe_does_not_read_past_kv_section(self) -> None:
        trailing = b"\x00" * 100000
        p = self._write("big.gguf", build_gguf(trailing=trailing))
        real_open = Path.open
        reads = []

        class Spy:
            def __init__(self, fh):
                self.fh = fh

            def read(self, n=-1):
                reads.append(n)
                return self.fh.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.fh.close()

        with mock.patch.object(Path, "open", lambda self, *a, **k: Spy(real_open(self, *a, **k))):
            r = gate.probe_gguf_v3_header(p)
        self.assertEqual(r["status"], "ok")
        self.assertEqual(sum(reads), r["kv_section_end_offset"])

    def test_quant_labels(self) -> None:
        for ft, label in ((0, "F32"), (1, "F16"), (2, "Q4_0"), (7, "Q8_0"), (19, "IQ2_XXS"), (37, "TQ2_0"), (99, "unknown_99")):
            p = self._write(f"q{ft}.gguf", build_gguf(file_type=ft))
            self.assertEqual(gate.probe_gguf_v3_header(p)["quantization"], label)

    def test_wrong_magic(self) -> None:
        r = gate.probe_gguf_v3_header(self._write("bad.gguf", build_gguf(magic=b"GGML")))
        self.assertEqual(r["status"], "header_invalid")
        self.assertEqual(r["reason"], "bad_magic")

    def test_version_2_rejected(self) -> None:
        r = gate.probe_gguf_v3_header(self._write("v2.gguf", build_gguf(version=2)))
        self.assertEqual(r["status"], "header_invalid")
        self.assertEqual(r["reason"], "unsupported_version")

    def test_truncated_header(self) -> None:
        data = build_gguf()
        r = gate.probe_gguf_v3_header(self._write("trunc.gguf", data[:-5]))
        self.assertEqual(r["status"], "header_invalid")
        self.assertEqual(r["reason"], "truncated_header")
        r2 = gate.probe_gguf_v3_header(self._write("tiny.gguf", b"GG"))
        self.assertEqual(r2["status"], "header_invalid")

    def test_unreadable_and_bounded(self) -> None:
        r = gate.probe_gguf_v3_header(self.d / "missing.gguf")
        self.assertEqual(r["status"], "header_invalid")
        self.assertEqual(r["reason"], "unreadable_file")
        r2 = gate.probe_gguf_v3_header(self._write("b.gguf", build_gguf()), max_header_bytes=8)
        self.assertEqual(r2["status"], "header_invalid")
        self.assertEqual(r2["reason"], "header_exceeds_max_header_bytes")


class ManifestAndGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.stage = Path(self._td.name) / "staging"
        self.stage.mkdir()
        (self.stage / "model.gguf").write_bytes(build_gguf())

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_close_256_vs_close_alias(self) -> None:
        r = gate.evaluate_sideload_gate("model.gguf", self.stage)
        self.assertTrue(r["ok"], r)
        m = r["manifest"]
        payload = {k: v for k, v in m.items() if k not in ("close_256", "close", "close_16_is_auth_primitive", "close_16_scope")}
        expect = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.assertEqual(m["close_256"], expect)
        self.assertEqual(len(m["close_256"]), 64)
        self.assertEqual(m["close"], m["close_256"][:16])
        self.assertEqual(len(m["close"]), 16)
        self.assertIs(m["close_16_is_auth_primitive"], False)
        self.assertEqual(m["close_16_scope"], "display_index_prefix_only")
        self.assertIs(r["close_16_is_auth_primitive"], False)
        self.assertIs(gate.accept_close_as_authorization(m["close"])["accepted"], False)
        self.assertIs(gate.accept_close_as_authorization(m["close_256"])["accepted"], False)
        # deterministic
        self.assertEqual(gate.evaluate_sideload_gate("model.gguf", self.stage)["close_256"], m["close_256"])

    def test_security_invariants(self) -> None:
        r = gate.evaluate_sideload_gate("model.gguf", self.stage)
        self.assertIs(r["ternary_as_key"], False)
        self.assertIs(r["parity_on_secret"], False)
        self.assertEqual(r["routing_math_only"], ["I2_S", "base243", "route_key"])
        self.assertEqual(r["cross_boundary_auth"], "not_implemented_here")
        self.assertEqual(r["cross_boundary_auth_placement"], "off_path")
        self.assertEqual(r["implemented_auth_primitives"], [])
        self.assertIs(r["new_crypto_claimed"], False)
        self.assertEqual(r["digest_anchor_pattern"], "kernel/ui/identity_binding.py:sha256_seal")
        self.assertEqual(r["protocol"], "goldend-osai-omega/1")
        self.assertEqual(r["rate"], 0.05)
        self.assertIs(r["model_pull"], False)
        self.assertEqual(r["bind"], "127.0.0.1")
        self.assertIs(r["watts_measured"], False)
        self.assertIs(r["m4_claimed"], False)
        self.assertIs(r["home_is_linux_kernel_tree"], False)
        self.assertEqual(r["c_kernel_owner"], "goldend")
        self.assertIs(r["auto_repair"], False)

    def test_dry_run_default_never_writes_or_networks(self) -> None:
        before = sorted(os.listdir(self.stage))
        with mock.patch("socket.socket", side_effect=AssertionError("network forbidden")), \
                mock.patch("socket.create_connection", side_effect=AssertionError("network forbidden")):
            r = gate.evaluate_sideload_gate("model.gguf", self.stage, manifest_out="manifest.json")
            r2 = gate.evaluate_sideload_gate("model.gguf", self.stage)
        self.assertTrue(r["ok"])
        self.assertIs(r["dry_run"], True)
        self.assertIs(r["applied"], False)
        self.assertEqual(r["writes_performed"], 0)
        self.assertEqual(r["network_calls"], 0)
        self.assertEqual(r["manifest_write"]["reason"], "dry_run_apply_false_write_skipped")
        self.assertIs(r2["dry_run"], True)
        self.assertEqual(sorted(os.listdir(self.stage)), before)
        self.assertFalse((self.stage / "manifest.json").exists())

    def test_apply_true_writes_manifest_only_inside_staging(self) -> None:
        r = gate.evaluate_sideload_gate("model.gguf", self.stage, apply=True, manifest_out="manifest.json")
        self.assertEqual(r["writes_performed"], 1)
        self.assertTrue((self.stage / "manifest.json").is_file())
        r2 = gate.evaluate_sideload_gate("model.gguf", self.stage, apply=True, manifest_out="../escape.json")
        self.assertEqual(r2["writes_performed"], 0)
        self.assertFalse((self.stage.parent / "escape.json").exists())

    def test_rejected_path_and_invalid_header_reported(self) -> None:
        r = gate.evaluate_sideload_gate("https://hf.co/x.gguf", self.stage)
        self.assertFalse(r["ok"])
        self.assertIsNone(r["gguf_header"])
        (self.stage / "bad.gguf").write_bytes(build_gguf(magic=b"NOPE"))
        r2 = gate.evaluate_sideload_gate("bad.gguf", self.stage)
        self.assertFalse(r2["ok"])
        self.assertEqual(r2["gguf_header"]["status"], "header_invalid")
        self.assertEqual(len(r2["close_256"]), 64)


class _MockOllama:
    def __init__(self, head_status: int) -> None:
        self.head_status = head_status
        self.calls = []

    def __call__(self, method, url, headers, body):
        self.calls.append({"method": method, "url": url, "headers": headers, "body": body})
        if "/api/pull" in url:
            raise AssertionError("/api/pull must never be called")
        if method == "HEAD":
            return {"status": self.head_status}
        return {"status": 200}


class TrackBBridgeTests(unittest.TestCase):
    def test_dry_run_default_plans_with_zero_transport_calls(self) -> None:
        m = _MockOllama(404)
        with mock.patch("socket.socket", side_effect=AssertionError("network forbidden")):
            r = bridge.sideload_local_model(D64, "local-qwen", "model.gguf", transport=m)
        self.assertIs(r["dry_run"], True)
        self.assertEqual(r["network_calls"], 0)
        self.assertEqual(m.calls, [])
        self.assertEqual(r["executed"], [])
        paths = [(s["method"], s["path"]) for s in r["planned"]]
        self.assertEqual(paths, [("HEAD", f"/api/blobs/sha256:{D64}"),
                                 ("POST", f"/api/blobs/sha256:{D64}"),
                                 ("POST", "/api/create")])
        self.assertTrue(all(s["url"].startswith("http://127.0.0.1:11434/") for s in r["planned"]))

    def test_head_404_uploads_then_creates_never_pulls(self) -> None:
        m = _MockOllama(404)
        r = bridge.sideload_local_model(D64, "local-qwen", "model.gguf", blob_bytes=b"GGUF....",
                                        num_ctx=4096, apply=True, transport=m)
        self.assertTrue(r["ok"], r)
        seq = [(c["method"], c["url"]) for c in m.calls]
        self.assertEqual(seq, [("HEAD", f"http://127.0.0.1:11434/api/blobs/sha256:{D64}"),
                               ("POST", f"http://127.0.0.1:11434/api/blobs/sha256:{D64}"),
                               ("POST", "http://127.0.0.1:11434/api/create")])
        self.assertEqual(m.calls[1]["body"], b"GGUF....")
        body = json.loads(m.calls[2]["body"].decode())
        self.assertEqual(body["model"], "local-qwen")
        self.assertEqual(body["files"], {"model.gguf": f"sha256:{D64}"})
        self.assertEqual(body["parameters"]["num_ctx"], 4096)
        self.assertEqual(body["parameters"]["temperature"], 0)
        self.assertIs(body["stream"], False)
        self.assertFalse(any("/api/pull" in c["url"] for c in m.calls))
        self.assertIs(r["pull_called"], False)
        self.assertEqual(r["network_calls"], 3)

    def test_head_200_skips_blob_upload(self) -> None:
        m = _MockOllama(200)
        r = bridge.sideload_local_model("sha256:" + D64, "local-qwen", "model.gguf", apply=True, transport=m)
        self.assertTrue(r["ok"], r)
        seq = [(c["method"], c["url"].rsplit("11434", 1)[1]) for c in m.calls]
        self.assertEqual(seq, [("HEAD", f"/api/blobs/sha256:{D64}"), ("POST", "/api/create")])
        body = json.loads(m.calls[1]["body"].decode())
        self.assertEqual(body["parameters"], {"num_ctx": bridge.DEFAULT_NUM_CTX, "temperature": 0})

    def test_rejects_non_loopback_base_urls(self) -> None:
        for bad in ("http://0.0.0.0:11434", "http://localhost:11434", "http://example.com:11434",
                    "http://192.168.1.5:11434", "https://127.0.0.1:11434", "http://[::]:11434"):
            with self.assertRaises(bridge.LoopbackOnlyError, msg=bad):
                bridge.sideload_local_model(D64, "m", "model.gguf", base_url=bad)
        self.assertEqual(bridge.require_loopback_base_url("http://127.0.0.1:11434/"), "http://127.0.0.1:11434")

    def test_rejects_truncated_16_hex_digest(self) -> None:
        with self.assertRaises(ValueError):
            bridge.sideload_local_model(D64[:16], "m", "model.gguf")
        for bad in ("", "zz" * 32, D64 + "00"):
            with self.assertRaises(ValueError):
                bridge.require_full_digest(bad)

    def test_pull_guard(self) -> None:
        with self.assertRaises(ValueError):
            bridge.guard_no_pull("/api/pull")
        with self.assertRaises(ValueError):
            bridge.guard_no_pull("http://127.0.0.1:11434/api/pull")
        with self.assertRaises(ValueError):
            bridge.require_loopback_base_url("http://127.0.0.1:11434/api/pull")
        bridge.guard_no_pull("/api/create")

    def test_default_transport_not_used_in_dry_run(self) -> None:
        with mock.patch.object(bridge, "_stdlib_loopback_transport", side_effect=AssertionError("no transport")):
            r = bridge.sideload_local_model(D64, "m", "model.gguf")
        self.assertEqual(r["network_calls"], 0)


class NoCryptoImportTests(unittest.TestCase):
    BANNED = {"hmac", "nacl", "cryptography", "ecdsa", "ed25519", "Crypto", "cryptodome", "pqcrypto", "oqs"}

    def test_no_crypto_or_signing_imports(self) -> None:
        for mod in (gate, bridge):
            tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.update(a.name.split(".")[0] for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.add(node.module.split(".")[0])
            self.assertFalse(names & self.BANNED, (mod.__file__, names & self.BANNED))
            self.assertTrue(names <= sys.stdlib_module_names | {"brain"}, names)

    def test_modules_resolve_to_repo_root_brain(self) -> None:
        for mod in (gate, bridge):
            self.assertEqual(Path(mod.__file__).resolve().parent, _ROOT / "brain")


if __name__ == "__main__":
    unittest.main()
