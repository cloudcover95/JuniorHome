import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
import numpy as np
from ports.osai.juniorllm.swarm_train import (
    PLANE_SHARDS, TOP3, _fold, _trits, shard_sample_hex, trit_consensus)
from ports.osai.juniorllm.engine import drift_ham, receipt, verify_chain

class TestSwarmTrain(unittest.TestCase):
    def test_six_planes_six_domains(self):
        self.assertEqual(len(PLANE_SHARDS), 6)
        self.assertEqual(len(set(PLANE_SHARDS.values())), 6)
        self.assertEqual(set(PLANE_SHARDS),
                         {"os","vault","notes","media","cad","stock"})
    def test_top3_identities(self):
        self.assertEqual(TOP3[0], "stell-06-comp-5-octa")
        self.assertIn("stell-09", TOP3[2])
    def test_fold_math(self):
        a={"w":np.array([3.,0.],dtype=np.float32)}
        b={"w":np.array([0.,3.],dtype=np.float32)}
        c={"w":np.array([3.,3.],dtype=np.float32)}
        out=_fold(a,b,c)["w"]  # (a+b-0.5c)/1.5 = [1,1]
        self.assertTrue(np.allclose(out,[1.,1.]))
    def test_trit_vote_and_pack(self):
        w=[{"w":np.array([10.,-10.,0.01])}]*2+[{"w":np.array([-10.,-10.,0.01])}]
        t=trit_consensus(w)
        self.assertEqual(t["sample_trits"][:3],[1,-1,0])
        self.assertEqual(len(t["sample_i2s_hex"]),128)
        self.assertGreater(t["mean_agreement"],0.5)
    def test_drift_and_chain(self):
        h=shard_sample_hex({"w":np.ones(256)})
        self.assertEqual(drift_ham(h,h),0)
        rows=[receipt("shard os","0"*16,"ab"*16,1)]
        rows.append(receipt("composite",rows[-1]["close"],"cd"*16,1))
        self.assertTrue(verify_chain(rows))

if __name__=="__main__":
    unittest.main()
