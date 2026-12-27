# ports/test_asahi_mlx_probe.py
import importlib.util, pathlib, platform, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import asahi_mlx_probe_handshake as a

class T(unittest.TestCase):
    def test_live_honest(self):
        f = a.live_facts(); p = a.probe()
        self.assertTrue(f["measured"] and p["measured"] and p["counted"])
        self.assertEqual((f["system"], f["machine"]), (platform.system(), platform.machine()))
        self.assertEqual(f["mlx_present"], importlib.util.find_spec("mlx") is not None)
        if f["machine"] != "aarch64" or f["system"] != "Linux":
            self.assertFalse(f["asahi"]); self.assertFalse(p["mlx_ready"])
        self.assertNotIn("mlx", sys.modules)
    def test_injected_and_anticon(self):
        ready = dict(a.DEFAULT_FACTS, asahi=True, gpu_driver=True, mlx_present=True)
        self.assertTrue(a.probe(ready)["mlx_ready"])
        self.assertFalse(a.probe(dict(ready, origin="manual"))["counted"])
        self.assertFalse(a.probe(dict(ready, socket=True))["mlx_ready"])
    def test_self_check(self): self.assertTrue(a.self_check()["ok"])
if __name__ == "__main__": unittest.main()
