# SPDX-License-Identifier: MIT
"""opt220 — glass219 efficiencies, mask-native.
Same 5D glass summary, seal and counts as glass219
expand(), without materializing 768 cell dicts:
pos/neg 64-bit masks are the primary form, score is
bit_count arithmetic, reflect folds are XOR-swap mask
permutations, pack/unpack is byte-spread table lookup,
shells/octants/UI nodes are popcount intersections.
Cells stay available as a lazy generator only.
Integer only, float refused, JUNIOR_SVD=0 (no SVD,
no linalg, no numpy), flags false sealed, train=false,
weights absent, analogue_only, hardware absent.
Pure, no I/O. Candidate staged, nothing wired.
MIT, AS IS, not responsible."""
from __future__ import annotations
import hashlib, json
SCHEMA="glass-array/1"; DIM=64; SIDE=4; GATE=-320
PLANES=("os","vault","notes","media","cad","stock")
AXES=("x","y","z","plane","bitplane")
BITPLANES=("pos","neg")
OPS=("reflect_x","reflect_y","reflect_z","rot_x90",
 "rot_y90","rot_z90","transpose_xy","invert")
FLAGS={k:False for k in ("mint","socket","fetch",
 "model_pull","ue5_launch","ml_kem","train","parquet",
 "render","spawn","advice","executed","actuate",
 "etch","laser")}
FULL=(1<<DIM)-1
_COORDS=tuple((j%SIDE,(j//SIDE)%SIDE,j//(SIDE*SIDE))
 for j in range(DIM))
def _mask_of(pred):
 m=0
 for j in range(DIM):
  if pred(j,_COORDS[j]): m|=1<<j
 return m
_SHELLS={}
for _j in range(DIM):
 _r2=sum((2*c-3)**2 for c in _COORDS[_j])
 _SHELLS[_r2]=_SHELLS.get(_r2,0)|(1<<_j)
_OCTANTS=tuple(_mask_of(lambda j,c,o=o:
 sum(1<<i for i,x in enumerate(c) if x>=2)==o)
 for o in range(8))
# byte spread: 8 bits -> even positions of 16 bits
_SPREAD=tuple(sum(((v>>k)&1)<<(2*k) for k in range(8))
 for v in range(256))
def _compress(w):
 return sum(((w>>(2*k))&1)<<k for k in range(8))
_comp=None  # 64k-entry table, built lazily
def _comp_table():
 global _comp
 if _comp is None:
  _comp=tuple(_compress(w) for w in range(65536))
 return _comp
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int):
  raise ValueError(n)
 return v
def _mask(v,n):
 v=_int(v,n)
 if v<0 or v>FULL: raise ValueError(n)
 return v
def _split(s):
 if not isinstance(s,str) or not s:
  raise ValueError("split_id")
 return s
def masks(vec):
 if not isinstance(vec,(list,tuple)) or len(vec)!=DIM:
  raise ValueError("dim64")
 pos=neg=0
 for j,x in enumerate(vec):
  if type(x) is not int or x not in (-1,0,1):
   raise ValueError("trit")
  if x==1: pos|=1<<j
  elif x==-1: neg|=1<<j
 return pos,neg
def vec_of(pos,neg):
 pos,neg=_mask(pos,"pos"),_mask(neg,"neg")
 if pos&neg: raise ValueError("overlap")
 return [1 if pos>>j&1 else -1 if neg>>j&1 else 0
         for j in range(DIM)]
def pack_masks(pos,neg,mode="gaia"):
 """Gaia I2_S internal 0x24; MS export-only 0x49.
 8 trits per 16-bit word via spread table."""
 pos,neg=_mask(pos,"pos"),_mask(neg,"neg")
 if pos&neg: raise ValueError("overlap")
 if mode=="gaia": lo,hi=pos,neg
 elif mode=="ms": lo,hi=FULL^(pos|neg),pos
 else: raise ValueError("mode")
 out=bytearray()
 for c in range(8):
  w=_SPREAD[lo>>(8*c)&255]|_SPREAD[hi>>(8*c)&255]<<1
  out+=w.to_bytes(2,"little")
 return out.hex()
def unpack_masks(hexs,mode="gaia"):
 if mode not in ("gaia","ms"): raise ValueError("mode")
 try: raw=bytes.fromhex(hexs)
 except (TypeError,ValueError): raise ValueError("hex")
 if len(raw)!=DIM//4: raise ValueError("dim64")
 comp=_comp_table(); lo=hi=0
 for c in range(8):
  w=int.from_bytes(raw[2*c:2*c+2],"little")
  lo|=comp[w]<<(8*c)
  hi|=comp[w>>1]<<(8*c)
 if lo&hi: raise ValueError("code3")
 if mode=="gaia": return lo,hi
 return hi,FULL^(lo|hi)
def score_masks(pa,na,pb,nb):
 """11*dot-9*ham_L1 gate-320, bit_count only.
 ham: one-zero counts 1, opposite counts 2."""
 pa,na,pb,nb=(_mask(pa,"pa"),_mask(na,"na"),
              _mask(pb,"pb"),_mask(nb,"nb"))
 if pa&na or pb&nb: raise ValueError("overlap")
 dot=((pa&pb).bit_count()+(na&nb).bit_count()
      -(pa&nb).bit_count()-(na&pb).bit_count())
 ham=(((pa|na)^(pb|nb)).bit_count()
      +2*((pa&nb)|(na&pb)).bit_count())
 s=11*dot-9*ham
 return {"score":s,"dot":dot,"ham":ham,"gate":GATE,
  "class":"etched" if s>GATE else
  "photon" if s==GATE else "passed"}
# reflect = index XOR constant (x^3, y^12, z^48):
# mask permutation by block swaps, no per-bit loop
_XOR={"reflect_x":3,"reflect_y":12,"reflect_z":48}
_SWAP={}
for _k in range(6):
 _s=1<<_k; _m=0
 for _j in range(DIM):
  if not _j>>_k&1: _m|=1<<_j
 _SWAP[_k]=(_s,_m)
def _xor_perm(mask,c):
 for k in range(6):
  if c>>k&1:
   s,m=_SWAP[k]
   mask=((mask&m)<<s)|((mask>>s)&m)
 return mask
_MAPS={
 "rot_x90":lambda x,y,z:(x,3-z,y),
 "rot_y90":lambda x,y,z:(z,y,3-x),
 "rot_z90":lambda x,y,z:(3-y,x,z),
 "transpose_xy":lambda x,y,z:(y,x,z)}
_TABLES={}
def _table(op):
 """Lazy byte-chunk tables: 8 chunks x 256 entries,
 built once per op, then 8 lookups per mask."""
 if op not in _TABLES:
  f=_MAPS[op]
  perm=[(lambda t:t[0]+4*t[1]+16*t[2])(f(*_COORDS[j]))
        for j in range(DIM)]
  tabs=[]
  for c in range(8):
   tab=[0]*256
   for v in range(256):
    m=0
    for k in range(8):
     if v>>k&1: m|=1<<perm[8*c+k]
    tab[v]=m
   tabs.append(tuple(tab))
  _TABLES[op]=tuple(tabs)
 return _TABLES[op]
def permute_mask(mask,op):
 mask=_mask(mask,"mask")
 if op in _XOR: return _xor_perm(mask,_XOR[op])
 if op=="invert": return mask
 if op not in _MAPS: raise ValueError("op")
 tabs=_table(op); out=0
 for c in range(8):
  out|=tabs[c][mask>>(8*c)&255]
 return out
def transform_masks(pos,neg,op):
 pos,neg=_mask(pos,"pos"),_mask(neg,"neg")
 if pos&neg: raise ValueError("overlap")
 if op=="invert": return neg,pos
 return permute_mask(pos,op),permute_mask(neg,op)
def row_masks(plane,pos,neg,mag_milli,split_id):
 if plane not in PLANES: raise ValueError("plane")
 pos,neg=_mask(pos,"pos"),_mask(neg,"neg")
 if pos&neg: raise ValueError("overlap")
 mag=_int(mag_milli,"mag")
 if mag<0: raise ValueError("mag")
 return {"plane":plane,"present":True,
  "pos_mask":pos,"neg_mask":neg,
  "pos":pos.bit_count(),"neg":neg.bit_count(),
  "zero":DIM-(pos|neg).bit_count(),
  "mag_milli":mag,"split_id":_split(split_id),
  "i2s_hex":pack_masks(pos,neg),
  "i2s_hex_ms":pack_masks(pos,neg,"ms"),
  "float_bytes":0}
def _check(r,split_id):
 if not isinstance(r,dict): raise ValueError("row")
 want=row_masks(r.get("plane"),r.get("pos_mask"),
  r.get("neg_mask"),r.get("mag_milli"),split_id)
 if r.get("split_id")!=split_id:
  raise ValueError("split_id")
 for k in ("pos","neg","zero","i2s_hex",
           "i2s_hex_ms","float_bytes"):
  if r.get(k)!=want[k]: raise ValueError("row_"+k)
 if r.get("present") is not True:
  raise ValueError("present")
 return want
def seal(body):
 raw=json.dumps(body,sort_keys=True,
  separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()
def expand_fast(rows,split_id):
 """Glass219 expand() body+seal, cells not built.
 Body identical, so close matches glass219 exactly;
 nodes (plane x octant) ride outside the seal."""
 split_id=_split(split_id); by={}
 for r in rows:
  c=_check(r,split_id)
  if c["plane"] in by: raise ValueError("duplicate")
  by[c["plane"]]=c
 out=[]
 for p in PLANES:
  if p in by: out.append(by[p])
  else:
   a=row_masks(p,0,0,0,split_id); a["present"]=False
   out.append(a)
 present=[r for r in out if r["present"]]
 shells={}; octants={}; nodes=[]
 for r2 in sorted(_SHELLS):
  nz=sum(((r["pos_mask"]|r["neg_mask"])
          &_SHELLS[r2]).bit_count() for r in present)
  tot=len(present)*_SHELLS[r2].bit_count()
  if present:
   shells[str(r2)]={"nonzero":nz,"zero":tot-nz}
 for o in range(8):
  nz=sum(((r["pos_mask"]|r["neg_mask"])
          &_OCTANTS[o]).bit_count() for r in present)
  tot=len(present)*_OCTANTS[o].bit_count()
  if present:
   octants[str(o)]={"nonzero":nz,"zero":tot-nz}
 for r in present:
  nz=r["pos_mask"]|r["neg_mask"]
  for o in range(8):
   etched=(nz&_OCTANTS[o]).bit_count()
   dens=etched*1000//16
   nodes.append({"id":r["plane"]+":"+str(o),
    "plane":r["plane"],"octant":o,"cells":16,
    "etched":etched,"density_milli":dens,
    "radius_milli":250+dens//2,
    "ring_milli":1000-dens,
    "label":r["plane"]+":"+str(o)+":"+
     str(etched)+"/16"})
 folds=[]; counts={"etched":0,"photon":0,
  "passed":0,"absent":0}
 for r in out:
  for axis in ("x","y","z","bitplane"):
   if r["present"]:
    p,n=r["pos_mask"],r["neg_mask"]
    if axis=="bitplane":
     s=score_masks(p,0,0,n)
    else:
     mp,mn=transform_masks(p,n,"reflect_"+axis)
     s=score_masks(p,n,mp,mn)
    f={"plane":r["plane"],"axis":axis,**s}
    counts[f["class"]]+=1
   else:
    f={"plane":r["plane"],"axis":axis,
       "score":None,"class":"absent"}
    counts["absent"]+=1
   folds.append(f)
 plane_folds=[]
 for a,b in (("os","stock"),("vault","cad"),
             ("notes","media")):
  ra,rb=by.get(a),by.get(b)
  if ra and rb:
   s=score_masks(ra["pos_mask"],ra["neg_mask"],
                 rb["pos_mask"],rb["neg_mask"])
   counts[s["class"]]+=1
   fp=(ra["pos_mask"]|rb["pos_mask"])&\
      ~(ra["neg_mask"]|rb["neg_mask"])&FULL
   fn=(ra["neg_mask"]|rb["neg_mask"])&\
      ~(ra["pos_mask"]|rb["pos_mask"])&FULL
   plane_folds.append({"pair":[a,b],**s,
    "fold_i2s_hex":pack_masks(fp,fn)})
  else:
   counts["absent"]+=1
   plane_folds.append({"pair":[a,b],"score":None,
    "class":"absent","fold_i2s_hex":None})
 cell_count=len(present)*DIM*2
 body={"schema":SCHEMA,"axes":list(AXES),
  "planes":list(PLANES),"bitplanes":list(BITPLANES),
  "side":SIDE,"dim":DIM,"split_id":split_id,
  "gate":GATE,"addresses":len(PLANES)*DIM*2,
  "present_mask":sum(1<<i for i,r in enumerate(out)
                     if r["present"]),
  "present":[r["plane"] for r in present],
  "absent":[r["plane"] for r in out
            if not r["present"]],
  "cell_count":cell_count,
  "absent_addresses":len(PLANES)*DIM*2-cell_count,
  "etched_cells":sum(r["pos"]+r["neg"]
                     for r in present),
  "shells":shells,"octants":octants,
  "folds":folds,"plane_folds":plane_folds,
  "fold_counts":counts,"fold_total":27,
  "mags_milli":[r["mag_milli"] for r in out],
  "packed_hex":"".join(r["i2s_hex"] for r in out),
  "packed_ms_hex":"".join(r["i2s_hex_ms"]
                          for r in out),
  "packed_bytes":len(PLANES)*DIM//4,
  "analogue_only":True,"hardware_present":False,
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True,"float_bytes":0}
 close=seal(body)
 return {**body,"nodes":nodes,"close":close[:16],
  "close_256":close}
def verify_fast(g):
 if not isinstance(g,dict): return False
 body={k:v for k,v in g.items()
       if k not in ("close","close_256","cells",
                    "nodes")}
 c=seal(body)
 return g.get("close_256")==c and g.get("close")==c[:16]
def cells(rows,split_id):
 """Lazy cell generator: glass219 cell dicts on
 demand, O(1) memory, never a 768-dict list."""
 split_id=_split(split_id)
 for r in rows:
  c=_check(r,split_id); pi=PLANES.index(c["plane"])
  v=vec_of(c["pos_mask"],c["neg_mask"])
  for j,t in enumerate(v):
   x,y,z=_COORDS[j]
   r2=sum((2*q-3)**2 for q in (x,y,z))
   octant=sum(1<<i for i,q in enumerate((x,y,z))
              if q>=2)
   for bi,bp in enumerate(BITPLANES):
    bit=1 if (bp=="pos" and t==1) or \
             (bp=="neg" and t==-1) else 0
    yield {"address":[x,y,z,pi,bi],
     "plane":c["plane"],"x":x,"y":y,"z":z,
     "bitplane":bp,"bit":bit,"trit":t,
     "orientation_milli":(t+1)*500,
     "retardance_milli":c["mag_milli"] if bit else 0,
     "r2":r2,"octant":octant}
def audit():
 return {"schema":SCHEMA,"ops":list(OPS),
  "addresses":len(PLANES)*DIM*2,
  "efficiencies":[
   "mask-native: no vec/cell materialization on "
   "summary path, O(planes) not O(768 dicts)",
   "score bit_count arithmetic, no dim64 loop",
   "reflect folds XOR-swap mask permutation",
   "rot/transpose lazy byte-chunk tables, "
   "8 lookups per mask",
   "pack/unpack byte-spread table, 8 words",
   "shells/octants/nodes popcount intersections",
   "cells lazy generator only, O(1) memory",
   "seal body identical to glass219: close parity "
   "is the proof, not a timing claim"],
  "divergences":[
   "logical address space, not physical 5D storage; "
   "etch/laser false, analogue_only=true",
   "timings are bench-measured per host, never "
   "sealed; watts unmeasured",
   "pore fold counts candidate, not wired"],
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True,"hardware_present":False}
# synthetic pattern masks, period lcm(3,5)=15 in (i,k)
_PAT={}
for _a in range(3):
 for _b in range(5):
  _p=_n=0
  for _j in range(DIM):
   if (_j+_a)%3==0: _p|=1<<_j
   elif (_j+_b)%5==0: _n|=1<<_j
  _PAT[(_a,_b)]=(_p,_n)
def bench(n=400):
 """Synthetic labelled, same pattern as glass219
 bench; counts and close must match it exactly."""
 n=_int(n,"n"); counts={"etched":0,"photon":0,
  "passed":0,"absent":0}; cells_n=etched=nodes=0
 for i in range(n):
  rows=[]
  for k,p in enumerate(PLANES):
   if (i+k)%4==0: continue
   pos,neg=_PAT[((i+k)%3,k%5)]
   rows.append(row_masks(p,pos,neg,1000+i+k,
                         "glass219-synth"))
  g=expand_fast(rows,"glass219-synth")
  cells_n+=g["cell_count"]; etched+=g["etched_cells"]
  nodes+=len(g["nodes"])
  for c in counts: counts[c]+=g["fold_counts"][c]
 body={"schema":SCHEMA,"n":n,"synthetic":True,
  "cells":cells_n,"etched_cells":etched,
  "ui_nodes":nodes,**counts,
  "fold_total":27*n,"train":False}
 return {**body,"close":seal(body)[:16]}
if __name__=="__main__":
 print(json.dumps(audit(),indent=1,sort_keys=True))
 print(json.dumps(bench(),sort_keys=True))
