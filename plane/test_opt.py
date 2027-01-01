# SPDX-License-Identifier: MIT
import os, sys, unittest
_here=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,_here)
sys.path.insert(0,os.path.join(_here,".."))
import opt

class T(unittest.TestCase):
 def rows(self):
  out=[]
  for k,p in enumerate(opt.PLANES):
   if k==2: continue
   v=[1 if (j+k)%3==0 else -1 if (j+k)%5==0 else 0
      for j in range(64)]
   pos,neg=opt.masks(v)
   out.append(opt.row_masks(p,pos,neg,1000+k,"t1"))
  return out
 def test_pack_anchor(self):
  pos,neg=opt.masks([0,1,-1,0]+[0]*60)
  self.assertTrue(opt.pack_masks(pos,neg).startswith("24"))
  self.assertTrue(opt.pack_masks(pos,neg,"ms").startswith("49"))
  self.assertEqual(opt.unpack_masks(opt.pack_masks(pos,neg)),(pos,neg))
  self.assertEqual(opt.unpack_masks(opt.pack_masks(pos,neg,"ms"),"ms"),(pos,neg))
 def test_code3_refused(self):
  with self.assertRaises(ValueError):
   opt.unpack_masks("03"+"00"*15)
 def test_score(self):
  pa,na=opt.masks([1]*64); pb,nb=opt.masks([-1]*64)
  s=opt.score_masks(pa,na,pb,nb)
  self.assertEqual((s["dot"],s["ham"],s["score"]),(-64,128,-1856))
  self.assertEqual(opt.score_masks(pa,na,pa,na)["score"],704)
 def test_transforms(self):
  v=[1 if j%3==0 else -1 if j%5==0 else 0 for j in range(64)]
  pos,neg=opt.masks(v)
  for op in ("reflect_x","reflect_y","reflect_z","transpose_xy"):
   p2,n2=opt.transform_masks(pos,neg,op)
   p3,n3=opt.transform_masks(p2,n2,op)
   self.assertEqual((p3,n3),(pos,neg),op)
  p,n=pos,neg
  for _ in range(4): p,n=opt.transform_masks(p,n,"rot_z90")
  self.assertEqual((p,n),(pos,neg))
  self.assertEqual(opt.transform_masks(pos,neg,"invert"),(neg,pos))
 def test_expand_parity_shape(self):
  g=opt.expand_fast(self.rows(),"t1")
  self.assertTrue(opt.verify_fast(g))
  self.assertEqual(g["addresses"],768)
  self.assertEqual(g["cell_count"],5*128)
  self.assertEqual(g["absent"],["notes"])
  self.assertEqual(g["fold_total"],27)
  self.assertEqual(sum(g["fold_counts"].values()),27)
  self.assertEqual(len(g["nodes"]),40)
  self.assertEqual(sum(n["cells"] for n in g["nodes"]),g["cell_count"])
  self.assertNotIn("cells",g)
 def test_cells_lazy(self):
  rows=self.rows(); it=opt.cells(rows,"t1")
  first=next(it)
  self.assertEqual(first["plane"],"os")
  self.assertEqual(1+sum(1 for _ in it),5*128)
 def test_refusals(self):
  with self.assertRaises(ValueError): opt.masks([0]*63)
  with self.assertRaises(ValueError): opt.masks([0.0]*64)
  with self.assertRaises(ValueError): opt.row_masks("os",1,1,0,"t")
  with self.assertRaises(ValueError): opt.row_masks("os",0,0,-1,"t")
  with self.assertRaises(ValueError): opt.permute_mask(0,"nope")
  rows=self.rows(); rows.append(rows[0])
  with self.assertRaises(ValueError): opt.expand_fast(rows,"t1")
 def test_tamper(self):
  g=opt.expand_fast(self.rows(),"t1")
  g["etched_cells"]+=1
  self.assertFalse(opt.verify_fast(g))
 def test_bench_close_matches_glass219(self):
  b=opt.bench(400)
  self.assertEqual(b["close"],"5e5c4b6d55c7a102")
  self.assertEqual((b["cells"],b["etched_cells"],b["ui_nodes"]),
                   (230400,53802,14400))
  self.assertEqual((b["etched"],b["photon"],b["passed"],b["absent"]),
                   (7201,0,599,3000))
 def test_flags(self):
  a=opt.audit()
  self.assertEqual(a["junior_svd"],0)
  self.assertFalse(any(a["flags"].values()))
  self.assertFalse(a["train"])
if __name__=="__main__": unittest.main()
