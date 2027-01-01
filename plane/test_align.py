# SPDX-License-Identifier: MIT
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import align
def rows():
 return [align.row("stock",[1]*64,900,"s1"),
         align.row("os",[1,-1,0,0]*16,1200,"s1"),
         align.row("notes",[0]*64,0,"s1")]
class T(unittest.TestCase):
 def test_canonical_order(self):
  a=align.align(rows(),"s1")
  self.assertEqual(a["planes"],list(align.PLANES))
  self.assertEqual([r["plane"] for r in a["array"]],
                   list(align.PLANES))
  self.assertEqual(a["present"],["os","notes","stock"])
  self.assertEqual(a["absent"],["vault","media","cad"])
  self.assertEqual(a["trits"],384)
 def test_absent_not_zero(self):
  a=align.align(rows(),"s1")
  notes=a["array"][2]; vault=a["array"][1]
  self.assertTrue(notes["present"])
  self.assertFalse(vault["present"])
  self.assertEqual(notes["vec"],vault["vec"])
  self.assertEqual(a["present_mask"],0b100101)
 def test_pack_roundtrip(self):
  a=align.align(rows(),"s1")
  self.assertEqual(a["packed_bytes"],96)
  b=align.unpack_array(a["packed_hex"],
   a["present_mask"],a["mags_milli"],"s1")
  self.assertEqual(b["packed_hex"],a["packed_hex"])
  self.assertEqual(b["close_256"],a["close_256"])
  self.assertTrue(align.verify(a))
 def test_gaia_ms_vectors(self):
  v=[0,1,-1,0]+[0]*60
  self.assertEqual(align.pack(v)[:2],"24")
  self.assertEqual(align.pack(v,"ms")[:2],"49")
  self.assertEqual(align.unpack(align.pack(v)),v)
  with self.assertRaises(ValueError):
   align.unpack("ff"*16)
 def test_refuses(self):
  bad=[align.row("os",[0]*64,0,"s2")]
  with self.assertRaises(ValueError):
   align.align(bad,"s1")
  with self.assertRaises(ValueError):
   align.align(rows()+rows()[:1],"s1")
  for args in [("nope",[0]*64,0,"s1"),
               ("os",[0]*63,0,"s1"),
               ("os",[1.0]*64,0,"s1"),
               ("os",[True]*64,0,"s1"),
               ("os",[0]*64,-1,"s1")]:
   with self.assertRaises(ValueError):
    align.row(*args)
  r=align.row("os",[1]*64,5,"s1"); r["pos_mask"]=0
  with self.assertRaises(ValueError):
   align.align([r],"s1")
 def test_pairs_denominator(self):
  a=align.align(rows(),"s1")
  self.assertEqual(sum(a["pair_counts"].values()),36)
  self.assertEqual(a["pair_counts"]["absent"],27)
  self.assertEqual(a["pairs"][0][0]["class"],"etched")
  self.assertEqual(a["pairs"][0][1]["class"],"absent")
 def test_fold_agreement(self):
  a=align.align(rows(),"s1")
  self.assertEqual(len(a["fold"]["vec"]),64)
  self.assertIsNone(
   a["fold"]["agreement_milli"]["vault"])
  self.assertIsNotNone(
   a["fold"]["agreement_milli"]["os"])
 def test_row_milli_integer(self):
  r=align.row_milli("cad",[1000]*32+[-1000]*32,"s1")
  self.assertEqual((r["pos"],r["neg"]),(32,32))
  self.assertEqual(r["mag_milli"],1000)
  z=align.row_milli("cad",[0]*64,"s1")
  self.assertEqual(z["zero"],64)
  with self.assertRaises(ValueError):
   align.row_milli("cad",[1.5]*64,"s1")
 def test_legacy_remap(self):
  self.assertEqual(align.LEGACY_TO_CANON,(0,1,2,5,4,3))
  for i,p in enumerate(align.LEGACY_ORDER):
   self.assertEqual(align.PLANES[align.LEGACY_TO_CANON[i]],p)
 def test_flags_bench(self):
  a=align.audit(); self.assertFalse(any(a["flags"].values()))
  self.assertFalse(a["train"])
  self.assertEqual(a["junior_svd"],0)
  b=align.bench(); self.assertEqual(b,align.bench())
  self.assertEqual(b["etched"]+b["photon"]+
   b["passed"]+b["absent"],b["pair_total"])
  self.assertTrue(b["synthetic"])
if __name__=="__main__": unittest.main()
