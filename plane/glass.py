# SPDX-License-Identifier: MIT
"""glass219 — 5D glass Descartes folding arrays.
Expands align218 (6 planes x dim64) into a 5D address
space: Descartes x/y/z (dim64 = 4x4x4 cube) x plane
(os/vault/notes/media/cad/stock) x bitplane (pos/neg).
768 addresses, lossless: trit = pos bit - neg bit.
Folds mirror each axis and score vec vs mirrored vec
gate-320 tie photon-held; absent plane never a measured
zero, denominators fixed. Glass/orientation/retardance
are labelled analogues only: no laser, no glass medium,
no physical 5D storage claimed, hardware absent.
Gaia I2_S internal (0x24), MS export-only labelled
(0x49). Flags false sealed, JUNIOR_SVD=0, train=false,
weights absent, goldend bench not trained/future-proof.
Pure, no I/O, integer milli, float refused. Candidate
staged, nothing wired. MIT, AS IS, not responsible."""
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
_GAIA={0:0,1:1,-1:2}; _MS={-1:0,0:1,1:2}
_GAIA_DEC={0:0,1:1,2:-1}; _MS_DEC={0:-1,1:0,2:1}
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int):
  raise ValueError(n)
 return v
def _vec(vec):
 if not isinstance(vec,(list,tuple)) or len(vec)!=DIM:
  raise ValueError("dim64")
 v=list(vec)
 if any(type(x) is not int or x not in (-1,0,1)
        for x in v):
  raise ValueError("trit")
 return v
def _split(split_id):
 if not isinstance(split_id,str) or not split_id:
  raise ValueError("split_id")
 return split_id
def coords(j):
 j=_int(j,"index")
 if j<0 or j>=DIM: raise ValueError("index")
 return (j%SIDE,(j//SIDE)%SIDE,j//(SIDE*SIDE))
def index(x,y,z):
 x,y,z=_int(x,"x"),_int(y,"y"),_int(z,"z")
 if not all(0<=c<SIDE for c in (x,y,z)):
  raise ValueError("coords")
 return x+SIDE*y+SIDE*SIDE*z
def address(plane,j,bitplane):
 if plane not in PLANES: raise ValueError("plane")
 if bitplane not in BITPLANES:
  raise ValueError("bitplane")
 x,y,z=coords(j)
 return [x,y,z,PLANES.index(plane),
         BITPLANES.index(bitplane)]
_COORDS=tuple((j%SIDE,(j//SIDE)%SIDE,j//(SIDE*SIDE))
 for j in range(DIM))
_RADIAL=tuple((sum((2*c-3)**2 for c in _COORDS[j]),
 sum(1<<i for i,c in enumerate(_COORDS[j]) if c>=2))
 for j in range(DIM))
def radial(j):
 """Descartes centre offsets doubled (odd, never 0):
 r2 shell + octant, integer only, no sqrt/float."""
 x,y,z=coords(j); d=(2*x-3,2*y-3,2*z-3)
 return {"d":list(d),"r2":sum(c*c for c in d),
  "octant":sum(1<<i for i,c in enumerate(d) if c>0)}
def pack(vec,mode="gaia"):
 v=_vec(vec)
 if mode not in ("gaia","ms"): raise ValueError("mode")
 enc=_GAIA if mode=="gaia" else _MS
 out=bytearray(DIM//4)
 for b in range(len(out)):
  for k in range(4):
   out[b]|=enc[v[b*4+k]]<<(k<<1)
 return out.hex()
def unpack(hexs,mode="gaia"):
 if mode not in ("gaia","ms"): raise ValueError("mode")
 dec=_GAIA_DEC if mode=="gaia" else _MS_DEC
 try: raw=bytes.fromhex(hexs)
 except (TypeError,ValueError): raise ValueError("hex")
 if len(raw)!=DIM//4: raise ValueError("dim64")
 v=[]
 for byte in raw:
  for k in range(4):
   c=(byte>>(k<<1))&3
   if c==3: raise ValueError("code3")
   v.append(dec[c])
 return v
def row(plane,vec,mag_milli,split_id):
 if plane not in PLANES: raise ValueError("plane")
 v=_vec(vec); mag=_int(mag_milli,"mag")
 if mag<0: raise ValueError("mag")
 pos=sum(1<<i for i,x in enumerate(v) if x==1)
 neg=sum(1<<i for i,x in enumerate(v) if x==-1)
 return {"plane":plane,"present":True,"vec":v,
  "pos_mask":pos,"neg_mask":neg,
  "pos":pos.bit_count(),"neg":neg.bit_count(),
  "zero":DIM-pos.bit_count()-neg.bit_count(),
  "mag_milli":mag,"split_id":_split(split_id),
  "i2s_hex":pack(v),"i2s_hex_ms":pack(v,"ms"),
  "float_bytes":0}
def _absent(plane,split_id):
 r=row(plane,[0]*DIM,0,split_id); r["present"]=False
 return r
def _check_row(r,split_id):
 if not isinstance(r,dict): raise ValueError("row")
 want=row(r.get("plane"),r.get("vec"),
          r.get("mag_milli"),split_id)
 if r.get("split_id")!=split_id:
  raise ValueError("split_id")
 for k in ("pos_mask","neg_mask","pos","neg","zero",
           "i2s_hex","i2s_hex_ms","float_bytes"):
  if r.get(k)!=want[k]: raise ValueError("row_"+k)
 if r.get("present") is not True:
  raise ValueError("present")
 return want
def _score(a,b):
 dot=sum(x*y for x,y in zip(a,b))
 ham=sum(abs(x-y) for x,y in zip(a,b)); s=11*dot-9*ham
 return {"score":s,"dot":dot,"ham":ham,"gate":GATE,
  "class":"etched" if s>GATE else
  "photon" if s==GATE else "passed"}
def score(a,b):
 return _score(_vec(a),_vec(b))
_MAPS={
 "reflect_x":lambda x,y,z:(3-x,y,z),
 "reflect_y":lambda x,y,z:(x,3-y,z),
 "reflect_z":lambda x,y,z:(x,y,3-z),
 "rot_x90":lambda x,y,z:(x,3-z,y),
 "rot_y90":lambda x,y,z:(z,y,3-x),
 "rot_z90":lambda x,y,z:(3-y,x,z),
 "transpose_xy":lambda x,y,z:(y,x,z)}
_INVERSE={"reflect_x":"reflect_x","reflect_y":"reflect_y",
 "reflect_z":"reflect_z","transpose_xy":"transpose_xy",
 "invert":"invert"}
_PERMS={op:tuple(index(*f(*_COORDS[j]))
 for j in range(DIM)) for op,f in _MAPS.items()}
_PERMS["invert"]=tuple(range(DIM))
def perm(op):
 """Column permutation: out[perm[j]] = vec[j]."""
 if op not in OPS: raise ValueError("op")
 return list(_PERMS[op])
def transform(vec,op):
 v=_vec(vec)
 if op not in OPS: raise ValueError("op")
 p=_PERMS[op]; out=[0]*DIM
 for j in range(DIM):
  out[p[j]]=-v[j] if op=="invert" else v[j]
 return out
def inverse_op(op):
 if op not in OPS: raise ValueError("op")
 if op in _INVERSE: return _INVERSE[op]
 return op+"x3"  # rot90 thrice; see transform_n
def transform_n(vec,op,n):
 n=_int(n,"n")
 if n<0: raise ValueError("n")
 v=_vec(vec)
 for _ in range(n%4 if op.startswith("rot_")
                else n%2):
  v=transform(v,op)
 return v
def fold_vec(vec,axis):
 """Mirror-fold one Descartes axis: dim32 sign-sum of
 mirrored pairs, tie/conflict 0. Axis x/y/z only."""
 v=_vec(vec)
 if axis not in ("x","y","z"): raise ValueError("axis")
 m=transform(v,"reflect_"+axis); seen=set(); out=[]
 agree=conflict=both_zero=0
 for j in range(DIM):
  k=_PERMS["reflect_"+axis][j]
  if j in seen: continue
  seen.add(j); seen.add(k)
  s=v[j]+m[j]  # m[j] is mirrored partner value
  out.append(1 if s>0 else -1 if s<0 else 0)
  if v[j]==m[j]==0: both_zero+=1
  elif v[j]==m[j]: agree+=1
  elif v[j]==-m[j] and v[j]!=0: conflict+=1
 return {"axis":axis,"vec":out,"dim":len(out),
  "agree":agree,"conflict":conflict,
  "both_zero":both_zero,"pairs":len(out),
  "agreement_milli":agree*1000//len(out)}
def _fold_score(vec,axis):
 v=_vec(vec)
 if axis=="bitplane":
  a=[1 if x==1 else 0 for x in v]
  b=[-1 if x==-1 else 0 for x in v]
  s=_score(a,b)
 elif axis in ("x","y","z"):
  s=_score(v,transform(v,"reflect_"+axis))
 else: raise ValueError("axis")
 return {"axis":axis,**s}
def expand(rows,split_id):
 """Expand aligned rows to 5D glass addresses.
 Cells emitted for present planes only; absent counted
 against the fixed 768 denominator, never invented."""
 split_id=_split(split_id); by={}
 for r in rows:
  c=_check_row(r,split_id)
  if c["plane"] in by: raise ValueError("duplicate")
  by[c["plane"]]=c
 out=[by.get(p) or _absent(p,split_id) for p in PLANES]
 present=[r for r in out if r["present"]]
 cells=[]; shells={}; octants={}
 for r in present:
  pi=PLANES.index(r["plane"])
  for j,t in enumerate(r["vec"]):
   x,y,z=_COORDS[j]; r2,octant=_RADIAL[j]
   for bp in BITPLANES:
    bit=1 if (bp=="pos" and t==1) or \
             (bp=="neg" and t==-1) else 0
    cells.append({"address":[x,y,z,pi,
     BITPLANES.index(bp)],
     "plane":r["plane"],"x":x,"y":y,"z":z,
     "bitplane":bp,"bit":bit,"trit":t,
     "orientation_milli":(t+1)*500,
     "retardance_milli":r["mag_milli"] if bit else 0,
     "r2":r2,"octant":octant})
   sh=shells.setdefault(str(r2),
    {"nonzero":0,"zero":0})
   sh["nonzero" if t else "zero"]+=1
   oc=octants.setdefault(str(octant),
    {"nonzero":0,"zero":0})
   oc["nonzero" if t else "zero"]+=1
 folds=[]; counts={"etched":0,"photon":0,
  "passed":0,"absent":0}
 for r in out:
  for axis in ("x","y","z","bitplane"):
   if r["present"]:
    f={"plane":r["plane"],**_fold_score(r["vec"],axis)}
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
   s=_score(ra["vec"],rb["vec"]); counts[s["class"]]+=1
   fv=[1 if u+v>0 else -1 if u+v<0 else 0
       for u,v in zip(ra["vec"],rb["vec"])]
   plane_folds.append({"pair":[a,b],**s,
    "fold_i2s_hex":pack(fv)})
  else:
   counts["absent"]+=1
   plane_folds.append({"pair":[a,b],"score":None,
    "class":"absent","fold_i2s_hex":None})
 body={"schema":SCHEMA,"axes":list(AXES),
  "planes":list(PLANES),"bitplanes":list(BITPLANES),
  "side":SIDE,"dim":DIM,"split_id":split_id,
  "gate":GATE,"addresses":len(PLANES)*DIM*2,
  "present_mask":sum(1<<i for i,r in enumerate(out)
                     if r["present"]),
  "present":[r["plane"] for r in present],
  "absent":[r["plane"] for r in out
            if not r["present"]],
  "cell_count":len(cells),
  "absent_addresses":len(PLANES)*DIM*2-len(cells),
  "etched_cells":sum(c["bit"] for c in cells),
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
 close=seal(body)  # cells deterministic from packed
 return {**body,"cells":cells,"close":close[:16],
  "close_256":close}
def reconstruct(cells,plane):
 """Lossless inverse: trit = pos bit - neg bit."""
 if plane not in PLANES: raise ValueError("plane")
 pos=[0]*DIM; neg=[0]*DIM; seen=set()
 for c in cells:
  if c.get("plane")!=plane: continue
  j=index(c.get("x"),c.get("y"),c.get("z"))
  bp=c.get("bitplane"); bit=_int(c.get("bit"),"bit")
  if bp not in BITPLANES or bit not in (0,1):
   raise ValueError("cell")
  if (j,bp) in seen: raise ValueError("duplicate")
  seen.add((j,bp))
  (pos if bp=="pos" else neg)[j]=bit
 if len(seen)!=DIM*2: raise ValueError("cells")
 return [p-n for p,n in zip(pos,neg)]
def unpack_glass(packed_hex,present_mask,mags,split_id):
 """Exact inverse of expand() packed form."""
 if not isinstance(packed_hex,str) or \
    len(packed_hex)!=len(PLANES)*DIM//2:
  raise ValueError("packed")
 mask=_int(present_mask,"mask")
 if mask<0 or mask>=(1<<len(PLANES)):
  raise ValueError("mask")
 if not isinstance(mags,(list,tuple)) or \
    len(mags)!=len(PLANES): raise ValueError("mags")
 rows=[]
 for i,p in enumerate(PLANES):
  mag=_int(mags[i],"mag")
  if mag<0: raise ValueError("mag")
  chunk=packed_hex[i*32:(i+1)*32]
  if mask>>i&1:
   rows.append(row(p,unpack(chunk),mag,split_id))
  elif mag!=0: raise ValueError("absent_mag")
  elif unpack(chunk)!=[0]*DIM:
   raise ValueError("absent_row")
 return expand(rows,split_id)
def seal(body):
 raw=json.dumps(body,sort_keys=True,
  separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()
def verify(g):
 if not isinstance(g,dict): return False
 if g.get("cell_count")!=len(g.get("cells",[])):
  return False
 body={k:v for k,v in g.items()
       if k not in ("close","close_256","cells")}
 c=seal(body)
 return g.get("close_256")==c and g.get("close")==c[:16]
RAILS=("mce:temporals","mce:actives")
PIPES=("pack","corpus","inference","mem","scene",
 "stock")
def ui(g,view_axis="z"):
 """Globe UI learnings (212-214) over glass cells:
 node x branch tree, dense aggregation plane x octant,
 visible/culled by view axis front half, focus order
 visible-only, labels cell+count only (no names ever),
 rails strand-qualified, pipe etch chips with
 denominators, empty labelled, zero tiles/network."""
 if not verify(g): raise ValueError("glass")
 if view_axis not in ("x","y","z"):
  raise ValueError("view_axis")
 ai="xyz".index(view_axis); agg={}
 for c in g["cells"]:
  key=(c["plane"],c["octant"])
  a=agg.setdefault(key,{"cells":0,"etched":0,
   "front":0})
  a["cells"]+=1; a["etched"]+=c["bit"]
  if c[view_axis]>=2: a["front"]+=1
 nodes=[]; branches=[]
 for (plane,octant),a in sorted(agg.items()):
  nid=plane+":"+str(octant)
  dens=a["etched"]*1000//a["cells"]
  visible=a["front"]*2>=a["cells"]
  nodes.append({"id":nid,"plane":plane,
   "octant":octant,"cells":a["cells"],
   "etched":a["etched"],"density_milli":dens,
   "radius_milli":250+dens//2,
   "ring_milli":1000-dens,"visible":visible,
   "culled":not visible,"selected":False,
   "expanded":False,
   "badge":a["etched"],
   "label":nid+":"+str(a["etched"])+"/"+
    str(a["cells"])})
  branches.append({"parent":plane,"child":nid,
   "cells":a["cells"],"etched":a["etched"],
   "expandable":True})
 pipes={}
 for name in PIPES:
  if name=="inference":
   pipes[name]={**g["fold_counts"],
    "denominator":g["fold_total"],"state":"live"}
  else:
   pipes[name]={"etched":0,"photon":0,"passed":0,
    "absent":0,"denominator":0,"state":"empty"}
 focus=[n["id"] for n in sorted(
  (n for n in nodes if n["visible"]),
  key=lambda n:(-n["density_milli"],n["id"]))]
 return {"schema":"glass-ui/1","view_axis":view_axis,
  "nodes":nodes,"branches":branches,
  "branch_cells":sum(b["cells"] for b in branches),
  "focus_order":focus,
  "rails":{r:True for r in RAILS},"pipes":pipes,
  "breadcrumb":["glass",g["split_id"]],
  "detail":None,"empty":not nodes,
  "empty_label":"empty" if not nodes else None,
  "tiles":False,"network":False,
  "names_in_payload":False}
def ui_state(g,view_axis="z"):
 u=ui(g,view_axis)
 return {**u,"selected":None,"expanded":[],
  "layers":{p:p in g["present"] for p in PLANES}}
def apply_ui(state,action):
 """Pure reducer (globe214): select/clear, expand/
 collapse, toggle rail/layer, rotate view axis label.
 Invalid refused, input untouched. Bare mce refused;
 only strand-qualified rails toggle."""
 if not isinstance(state,dict) or     not isinstance(action,dict):
  raise ValueError("action")
 s=json.loads(json.dumps(state)); op=action.get("op")
 ids={n["id"] for n in s.get("nodes",[])}
 if op=="select":
  if action.get("id") not in ids:
   raise ValueError("node")
  s["selected"]=action["id"]
  for n in s["nodes"]:
   n["selected"]=n["id"]==s["selected"]
  s["detail"]=next(n for n in s["nodes"]
                    if n["selected"])
 elif op=="clear":
  s["selected"]=None; s["detail"]=None
  for n in s["nodes"]: n["selected"]=False
 elif op in ("expand","collapse"):
  if action.get("id") not in ids:
   raise ValueError("node")
  ex=set(s.get("expanded",[]))
  (ex.add if op=="expand" else ex.discard)(
   action["id"])
  s["expanded"]=sorted(ex)
  for n in s["nodes"]:
   n["expanded"]=n["id"] in ex
 elif op=="toggle_rail":
  rail=action.get("rail")
  if rail not in RAILS: raise ValueError("rail")
  s["rails"][rail]=not s["rails"][rail]
 elif op=="toggle_layer":
  layer=action.get("layer")
  if layer not in PLANES: raise ValueError("layer")
  s["layers"][layer]=not s["layers"][layer]
 elif op=="rotate":
  axis=action.get("axis")
  if axis not in ("x","y","z"):
   raise ValueError("axis")
  s["view_axis"]=axis
 else: raise ValueError("op")
 return s

def audit():
 return {"schema":SCHEMA,"axes":list(AXES),
  "ops":list(OPS),"addresses":len(PLANES)*DIM*2,
  "divergences":[
   "5D glass is a logical address space, not physical "
   "5D optical storage; no laser/glass hardware, "
   "etch/laser flags false, analogue_only=true",
   "x/y/z are Descartes folds of dim64 (4x4x4); "
   "plane and bitplane are logical axes, not "
   "physical dimensions",
   "orientation/retardance milli are derived labels "
   "from trit/mag, not measured birefringence",
   "Flagstaff v1-v6 carry zero plane vectors; fold "
   "counts are candidate pore input, not wired",
   "goldend/indexing.py plane tail diverges; rows "
   "enter by plane name, never position alone",
   "globe UI learnings212-214: node/branch dense "
   "aggregation, visible/culled, focus visible-only, "
   "labels cell+count, names never in payload, "
   "rails strand-qualified, pipes denominators, "
   "empty labelled, pure reducer, zero tiles"],
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True,"hardware_present":False}
def bench(n=400):
 """Synthetic labelled: rotating present planes."""
 n=_int(n,"n"); counts={"etched":0,"photon":0,
  "passed":0,"absent":0}; cells=etched=nodes=0
 for i in range(n):
  rows=[]
  for k,p in enumerate(PLANES):
   if (i+k)%4==0: continue
   v=[1 if (j+i+k)%3==0 else -1 if (j+k)%5==0
      else 0 for j in range(DIM)]
   rows.append(row(p,v,1000+i+k,"glass219-synth"))
  g=expand(rows,"glass219-synth")
  cells+=g["cell_count"]; etched+=g["etched_cells"]
  nodes+=len(ui(g)["nodes"])
  for c in counts: counts[c]+=g["fold_counts"][c]
 body={"schema":SCHEMA,"n":n,"synthetic":True,
  "cells":cells,"etched_cells":etched,
  "ui_nodes":nodes,**counts,
  "fold_total":27*n,"train":False}
 return {**body,"close":seal(body)[:16]}
if __name__=="__main__":
 print(json.dumps(audit(),indent=1,sort_keys=True))
 print(json.dumps(bench(),sort_keys=True))
