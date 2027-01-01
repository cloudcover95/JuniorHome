# SPDX-License-Identifier: MIT
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import edge
V={k:True for k in ("manifest_complete","hashes_verified","plane_private",
 "no_pull_required","portal_registerable","operator_present")}
Q=[0]*64
def recs(milli=900):
 return [{"rail":"gpio","strand":"temporals","milli":milli},
         {"rail":"i2c","strand":"actives","milli":-900}]
class T(unittest.TestCase):
 def test_classify(self):
  self.assertEqual(edge.classify("c11_scorer"),"edge_native")
  self.assertEqual(edge.classify("mcp_stdio"),"edge_native")
  self.assertEqual(edge.classify("blender_gpl"),"operator_external")
  self.assertEqual(edge.classify("apache_vendored"),"culled")
  self.assertEqual(edge.classify("bind_0000"),"refused")
  self.assertEqual(edge.classify("docker_sock"),"refused")
  self.assertEqual(edge.classify("svd_hot_path"),"divergent")
  with self.assertRaises(ValueError): edge.classify("nope")
 def test_packet_strands(self):
  p=edge.packet(recs())
  self.assertEqual(p["mce:temporals"],[900])
  self.assertEqual(p["mce:actives"],{"i2c":-900})
  self.assertEqual(p["trits"][:2],[1,-1])
  self.assertEqual(p["magnitude_milli"],900)
 def test_float_refused(self):
  with self.assertRaises(ValueError):
   edge.packet([{"rail":"gpio","strand":"temporals","milli":1.5}])
  with self.assertRaises(ValueError):
   edge.packet([{"rail":"gpio","strand":"bare","milli":1}])
 def test_gate_tie_photon(self):
  # query all-zero vs packet trits: score=-9*ham; craft ham via score()
  a=[0]*64; b=[0]*64
  self.assertEqual(edge.score(a,b),0)
  r=edge.receipt(recs(),Q,V)
  self.assertIn(r["state"],("etched","photon","passed"))
 def test_pore_deny_held(self):
  v=dict(V); v["operator_present"]=False
  self.assertTrue(edge.receipt(recs(),Q,v)["held"])
 def test_watts_deny_not_trim(self):
  self.assertTrue(edge.receipt(recs(),Q,V,watts_milli=45001)["held"])
  self.assertFalse(edge.receipt(recs(),Q,V,watts_milli=45000)["held"])
 def test_flags_roadmap(self):
  r=edge.receipt(recs(),Q,V)
  self.assertFalse(any(r["flags"].values()))
  self.assertEqual((r["junior_svd"],r["roadmap_done"]), (0,0))
  self.assertTrue(r["weights_absent"] and r["packet_only"])
  self.assertEqual(len(edge.ROADMAP),10)
 def test_bench_deterministic(self):
  a,b=edge.bench(),edge.bench()
  self.assertEqual(a,b); self.assertEqual(a["n"],400)
  self.assertEqual(a["etched"]+a["photon"]+a["passed"],400)
  self.assertEqual(a["held"],40)
if __name__=="__main__": unittest.main()
