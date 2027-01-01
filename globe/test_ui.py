# SPDX-License-Identifier: MIT
import os,sys,unittest
sys.path.insert(0,os.path.dirname(__file__))
sys.path.insert(0,os.path.join(os.path.dirname(__file__),".."))
import ui
def pay():
 return ui._synthetic(0)
class T(unittest.TestCase):
 def test_nodes(self):
  ns=ui.node_elements(pay(),selected=pay()["nodes"][0]["cell"])
  self.assertEqual(len(ns),32); self.assertTrue(ns[0]["selected"])
  self.assertGreater(ns[0]["radius_milli"],2000)
  self.assertNotIn("name",str(ns).lower().replace("names",""))
 def test_focus_visible_only(self):
  ns=ui.node_elements(pay())
  culled=[n for n in ns if n["state"]=="culled"]
  self.assertTrue(all(n["focus_index"]==-1 for n in culled))
 def test_branches(self):
  bs=ui.branch_elements(pay())
  self.assertTrue(bs); self.assertEqual(
   sum(b["count"] for b in bs),pay()["total"])
 def test_parent(self):
  self.assertEqual(ui.parent([5,7,3]),[4,3,1])
  self.assertIsNone(ui.parent([0,0,0]))
 def test_rails_bare_refused(self):
  self.assertEqual(len(ui.rail_elements()),2)
  with self.assertRaises(ValueError): ui.rail_elements({"mce":True})
 def test_pipes(self):
  ps=ui.pipe_elements({"scene":{"etched":3,"photon":1,"passed":2}})
  scene=[p for p in ps if p["pipe"]=="scene"][0]
  self.assertEqual(scene["scored"],6); self.assertEqual(scene["gate"],-320)
  with self.assertRaises(ValueError): ui.pipe_elements({"bogus":{}})
 def test_reducer_pure(self):
  s=ui.default_state(); s2=ui.apply(s,{"op":"select","cell":[5,1,2]})
  self.assertIsNone(s["selected"]); self.assertEqual(s2["selected"],[5,1,2])
  s3=ui.apply(s2,{"op":"set_level","level":6})
  self.assertIsNone(s3["selected"]); self.assertEqual(s3["level"],6)
 def test_reducer_refuses(self):
  s=ui.default_state()
  for a in ({"op":"toggle_rail","rail":"mce"},
            {"op":"rotate","lat_e6":999_000_000,"lon_e6":0},
            {"op":"bogus"},{"op":"toggle_layer","layer":"Bad Name"}):
   with self.assertRaises(ValueError): ui.apply(s,a)
 def test_panel_empty(self):
  p=ui.panel({"schema":"globe/1","total":0,"cells":0,"level":5,
   "nodes":[],"empty":True})
  self.assertTrue(p["header"]["empty"]); self.assertIsNone(p["detail"])
  self.assertFalse(p["personal_data_in_payload"])
 def test_bench_deterministic(self):
  self.assertEqual(ui.bench(50),ui.bench(50))
  self.assertFalse(any(ui.FLAGS.values()))
if __name__=="__main__": unittest.main()
