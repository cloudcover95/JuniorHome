# SPDX-License-Identifier: MIT
import os,sys,unittest
sys.path.insert(0,os.path.dirname(__file__))
import tab
class T(unittest.TestCase):
 def test_tab(self):
  t=tab.tab(modules=[{"slot":1,"name":"JuniorHome",
   "pin":"live","state":"ok"}],vec=[1]*64)
  self.assertTrue(t["one_tab"]); self.assertEqual(
   t["telemetry"]["pos"],64)
 def test_absent(self):
  t=tab.tab(); self.assertEqual(
   t["telemetry"]["state"],"absent")
  self.assertTrue(t["weights_absent"])
 def test_score_tie(self):
  # dot/ham constructed: identical zeros score 0 etched
  self.assertEqual(tab.score([0]*64,[0]*64)["class"],
   "etched")
 def test_float_refused(self):
  with self.assertRaises(ValueError):
   tab.telemetry([0.0]*64)
 def test_rail_bare_refused(self):
  with self.assertRaises(ValueError):
   tab.rail_elements(("mce",))
 def test_desk_abstain(self):
  d=tab.research_desk(["hit","abstain"])
  self.assertEqual(d["scored"],2)
  self.assertFalse(d["advice"])
 def test_reducer(self):
  t=tab.tab(); n=tab.apply(t,{"op":"section",
   "section":"research"})
  self.assertEqual(n["section"],"research")
  self.assertEqual(t["section"],"modules")
  with self.assertRaises(ValueError):
   tab.apply(t,{"op":"nope"})
 def test_bench(self):
  b=tab.bench(); self.assertEqual(
   b["etched"]+b["photon"]+b["passed"],400)
  self.assertEqual(b,tab.bench())
if __name__=="__main__": unittest.main()
