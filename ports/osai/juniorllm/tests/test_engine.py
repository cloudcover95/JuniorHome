import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from ports.osai.juniorllm.engine import *
class T(unittest.TestCase):
 def test_flags(self): self.assertFalse(any(FLAGS.values()))
 def test_chain(self):
  a=receipt("a"); b=receipt("b",a["close"],"24",1)
  self.assertTrue(verify_chain([a,b])); self.assertFalse(verify_chain([b,a]))
 def test_adapter(self):
  r=web3node_adapter([0,1,-1,0]); self.assertEqual(r["gaia_hex"],"24"); self.assertEqual(r["ms_hex"],"49"); self.assertTrue(r["parity"])
 def test_recursion_caps(self):
  self.assertFalse(recursion_step([],"24",MAX_DEPTH)["continue"])
  self.assertTrue(recursion_step([],"24",1)["continue"])
 def test_drift(self): self.assertEqual(drift_ham("24","24"),0)
 def test_web3node_all(self):
  r=web3node_all_check(); self.assertGreater(r["modules"],700); self.assertEqual(r["compile_fail"],[])
 def test_stock_paper(self):
  r=stock_adapter([0.02,-0.01,0.03,0.04]); self.assertTrue(r["paper_only"]); self.assertFalse(r["broker"])
  self.assertLessEqual(r["notional_c"],25000); self.assertFalse(r["kill_switch_test"]["pass"])
if __name__=="__main__": unittest.main()
