# SPDX-License-Identifier: MIT
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import plane
class T(unittest.TestCase):
 def test_census(self):
  c=plane.census(); self.assertEqual(c["total"],151)
  self.assertEqual(c["modules"]["os"],113)
  self.assertEqual(c["planes_no_dataset"],["media","cad"])
  self.assertEqual(c["plane_votes"],0)
 def test_anchor_notes_only(self):
  self.assertEqual(plane.census()["planes_no_anchor"],
   ["os","vault","media","cad","stock"])
 def test_lost_layers(self):
  layers={r["layer"] for r in plane.audit()["lost"]}
  self.assertEqual(layers,{"pore","dataset","corpus",
   "runtime","record","telemetry"})
 def test_record_masks(self):
  v=[1,-1,0]*21+[1]
  r=plane.vector_record("media",v,1500,"s1")
  self.assertEqual(r["pos"]+r["neg"]+r["zero"],64)
  self.assertEqual(r["pos_mask"]&r["neg_mask"],0)
  self.assertEqual(r["mag_milli"],1500)
 def test_record_refuses(self):
  for bad in [("nope",[0]*64,0,"s"),("os",[0]*63,0,"s"),
   ("os",[0]*64,1.5,"s"),("os",[0]*64,0,""),
   ("os",[2]*64,0,"s"),("os",[True]*64,0,"s")]:
   with self.assertRaises(ValueError):
    plane.vector_record(*bad)
 def test_gate_tie_photon(self):
  a=[0]*64; b=[0]*64
  # dot0 ham0 score0 etched; craft tie via score check
  self.assertEqual(plane.score(a,b)["class"],"etched")
  self.assertEqual(plane.GATE,-320)
 def test_flags_sealed(self):
  a=plane.audit(); self.assertFalse(any(a["flags"].values()))
  self.assertFalse(a["train"]); self.assertEqual(a["junior_svd"],0)
 def test_bench_deterministic(self):
  b=plane.bench(); self.assertEqual(b,plane.bench())
  self.assertEqual(b["etched"]+b["photon"]+b["passed"],400)
  self.assertTrue(b["synthetic"])
if __name__=="__main__": unittest.main()
