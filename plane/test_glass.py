# SPDX-License-Identifier: MIT
import pathlib, sys, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import glass
def rows():
 return [glass.row("stock",[1]*64,900,"s1"),
         glass.row("os",[1,-1,0,0]*16,1200,"s1"),
         glass.row("notes",[0]*64,0,"s1")]
class T(unittest.TestCase):
 def test_coords_bijection(self):
  seen={glass.coords(j) for j in range(64)}
  self.assertEqual(len(seen),64)
  for j in range(64):
   self.assertEqual(glass.index(*glass.coords(j)),j)
  self.assertEqual(glass.coords(0),(0,0,0))
  self.assertEqual(glass.coords(63),(3,3,3))
  self.assertEqual(glass.address("stock",63,"neg"),
                   [3,3,3,5,1])
 def test_expand_denominator(self):
  g=glass.expand(rows(),"s1")
  self.assertEqual(g["axes"],list(glass.AXES))
  self.assertEqual(g["addresses"],768)
  self.assertEqual(g["cell_count"],3*128)
  self.assertEqual(g["absent_addresses"],3*128)
  self.assertEqual(g["present_mask"],0b100101)
  self.assertEqual(g["fold_total"],27)
  self.assertEqual(sum(g["fold_counts"].values()),27)
  self.assertTrue(g["analogue_only"])
  self.assertFalse(g["hardware_present"])
  self.assertFalse(g["flags"]["etch"])
 def test_bitplane_lossless(self):
  g=glass.expand(rows(),"s1")
  for r in rows():
   self.assertEqual(
    glass.reconstruct(g["cells"],r["plane"]),
    r["vec"])
  self.assertEqual(g["etched_cells"],64+32)
 def test_fold_symmetry(self):
  v=[1,-1,0,0]*16
  f=glass.fold_vec(v,"x")
  self.assertEqual(f["dim"],32)
  self.assertEqual(f["pairs"],32)
  sym=glass.transform(v,"reflect_x")
  self.assertEqual(glass.score(sym,sym)["class"],
                   "etched")
  anti=glass.transform(v,"invert")
  self.assertEqual(glass.score(v,anti)["dot"],
                   -sum(x*x for x in v))
 def test_transforms(self):
  v=list(range(64))
  vec=[1 if j%3==0 else -1 if j%5==0 else 0
       for j in v]
  for op in glass.OPS:
   p=glass.perm(op)
   self.assertEqual(sorted(p),v)
  self.assertEqual(glass.transform_n(vec,"rot_z90",4),
                   vec)
  self.assertEqual(glass.transform_n(vec,"reflect_x",2),
                   vec)
  self.assertEqual(
   glass.transform(glass.transform(vec,"invert"),
                   "invert"),vec)
 def test_plane_fold_absent(self):
  g=glass.expand(rows(),"s1")
  pairs={tuple(f["pair"]):f for f in g["plane_folds"]}
  self.assertEqual(pairs[("os","stock")]["class"],
                   "passed")
  self.assertEqual(pairs[("vault","cad")]["class"],
                   "absent")
  self.assertIsNone(pairs[("vault","cad")]["score"])
 def test_pack_roundtrip_verify(self):
  g=glass.expand(rows(),"s1")
  self.assertEqual(g["packed_bytes"],96)
  h=glass.unpack_glass(g["packed_hex"],
   g["present_mask"],g["mags_milli"],"s1")
  self.assertEqual(h["packed_hex"],g["packed_hex"])
  self.assertEqual(h["close_256"],g["close_256"])
  self.assertTrue(glass.verify(g))
  bad=dict(g); bad["etched_cells"]=999
  self.assertFalse(glass.verify(bad))
 def test_radial_shells(self):
  self.assertEqual(glass.radial(0)["r2"],27)
  self.assertEqual(glass.radial(21)["r2"],3)
  g=glass.expand(rows(),"s1")
  total=sum(s["nonzero"]+s["zero"]
            for s in g["shells"].values())
  self.assertEqual(total,3*64)
 def test_refusals(self):
  with self.assertRaises(ValueError):
   glass.row("os",[0.5]*64,0,"s1")
  with self.assertRaises(ValueError):
   glass.row("os",[0]*63,0,"s1")
  with self.assertRaises(ValueError):
   glass.expand(rows()+rows()[:1],"s1")
  with self.assertRaises(ValueError):
   glass.coords(64)
  with self.assertRaises(ValueError):
   glass.transform([0]*64,"shear")
  with self.assertRaises(ValueError):
   glass.fold_vec([0]*64,"plane")
 def test_globe_ui_learnings(self):
  g=glass.expand(rows(),"s1"); u=glass.ui(g)
  self.assertEqual(u["branch_cells"],g["cell_count"])
  self.assertEqual(sum(b["cells"] for b in
   u["branches"]),g["cell_count"])
  vis={n["id"] for n in u["nodes"] if n["visible"]}
  self.assertEqual(set(u["focus_order"]),vis)
  self.assertFalse(u["names_in_payload"])
  self.assertFalse(u["tiles"]); self.assertFalse(u["empty"])
  self.assertEqual(u["pipes"]["inference"]
   ["denominator"],27)
  self.assertEqual(u["pipes"]["pack"]["state"],"empty")
  for n in u["nodes"]:
   self.assertIn(str(n["etched"]),n["label"])
 def test_ui_reducer(self):
  g=glass.expand(rows(),"s1"); st=glass.ui_state(g)
  nid=st["nodes"][0]["id"]
  s2=glass.apply_ui(st,{"op":"select","id":nid})
  self.assertEqual(s2["selected"],nid)
  self.assertIsNone(st["selected"])  # input untouched
  s3=glass.apply_ui(s2,{"op":"toggle_rail",
   "rail":"mce:actives"})
  self.assertFalse(s3["rails"]["mce:actives"])
  with self.assertRaises(ValueError):
   glass.apply_ui(st,{"op":"toggle_rail","rail":"mce"})
  with self.assertRaises(ValueError):
   glass.apply_ui(st,{"op":"select","id":"nope"})
  empty=glass.ui(glass.expand([],"s1"))
  self.assertTrue(empty["empty"])
  self.assertEqual(empty["empty_label"],"empty")
 def test_bench_deterministic(self):
  a=glass.bench(); b=glass.bench()
  self.assertEqual(a,b)
  self.assertEqual(a["fold_total"],27*400)
  self.assertEqual(a["etched"]+a["photon"]+
   a["passed"]+a["absent"],27*400)
if __name__=="__main__":
 unittest.main()
