# SPDX-License-Identifier: MIT
"""align218 — trit arrays aligned to plane vectors.
One array = 6 rows x dim64, row-major in canonical plane
order os/vault/notes/media/cad/stock, column j meaning the
same slot in every row. Plane identity, pos/neg masks,
magnitude milli outside, split_id, and present/absent
cross every layer; absent is never a measured zero row.
Gaia I2_S internal (0x24), MS export-only labelled (0x49).
Gate-320 tie photon-held, flags false sealed, JUNIOR_SVD=0,
train=false, weights absent, goldend bench protocol not
trained/future-proof. Pure, no I/O, integer milli, float
refused. Candidate staged, nothing wired.
MIT, AS IS, not responsible."""
from __future__ import annotations
import hashlib, json
SCHEMA="trit-array/1"; DIM=64; GATE=-320
PLANES=("os","vault","notes","media","cad","stock")
# goldend/indexing.py order diverges; remap, never reorder
# data silently: canonical index of each legacy position.
LEGACY_ORDER=("os","vault","notes","stock","cad","media")
LEGACY_TO_CANON=tuple(PLANES.index(p) for p in LEGACY_ORDER)
FLAGS={k:False for k in ("mint","socket","fetch",
 "model_pull","ue5_launch","ml_kem","train","parquet",
 "render","spawn","advice","executed","actuate")}
_GAIA={0:0,1:1,-1:2}; _MS={-1:0,0:1,1:2}
_GAIA_DEC={0:0,1:1,2:-1}; _MS_DEC={0:-1,1:0,2:1}
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int):
  raise ValueError(n)
 return v
def _vec(vec):
 if not isinstance(vec,(list,tuple)) or len(vec)!=DIM:
  raise ValueError("dim64")
 v=[_int(x,"trit") for x in vec]
 if any(x not in (-1,0,1) for x in v):
  raise ValueError("trit")
 return v
def _split(split_id):
 if not isinstance(split_id,str) or not split_id:
  raise ValueError("split_id")
 return split_id
def pack(vec,mode="gaia"):
 v=_vec(vec); enc=_GAIA if mode=="gaia" else _MS
 if mode not in ("gaia","ms"): raise ValueError("mode")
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
def row_milli(plane,vals,split_id):
 """Integer junior_absmean: Winsor-P95 cap, strict
 deadband 2*|v|*n > sum(capped|v|), tie -> 0."""
 if not isinstance(vals,(list,tuple)) or len(vals)!=DIM:
  raise ValueError("dim64")
 v=[_int(x,"milli") for x in vals]
 cap=sorted(abs(x) for x in v)[int((DIM-1)*95//100)]
 clipped=[max(-cap,min(cap,x)) for x in v]
 total=sum(abs(x) for x in clipped)
 if total==0:
  return row(plane,[0]*DIM,0,split_id)
 vec=[1 if 2*x*DIM>total else -1 if -2*x*DIM>total
      else 0 for x in clipped]
 return row(plane,vec,total//DIM,split_id)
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
def score(a,b):
 a=_vec(a); b=_vec(b)
 dot=sum(x*y for x,y in zip(a,b))
 ham=sum(abs(x-y) for x,y in zip(a,b)); s=11*dot-9*ham
 return {"score":s,"dot":dot,"ham":ham,"gate":GATE,
  "class":"etched" if s>GATE else
  "photon" if s==GATE else "passed"}
def align(rows,split_id):
 """Align present rows into the fixed 6x64 array.
 Missing plane -> absent placeholder, present_mask bit
 clear. Duplicate/unknown/split-mismatch refused."""
 split_id=_split(split_id); by={}
 for r in rows:
  c=_check_row(r,split_id)
  if c["plane"] in by: raise ValueError("duplicate")
  by[c["plane"]]=c
 out=[by.get(p) or _absent(p,split_id) for p in PLANES]
 present=[r for r in out if r["present"]]
 fold=[]
 for j in range(DIM):
  s=sum(r["vec"][j] for r in present)
  fold.append(1 if s>0 else -1 if s<0 else 0)
 agree={}
 for r in out:
  agree[r["plane"]]=(sum(1 for a,b in zip(r["vec"],fold)
   if a==b)*1000//DIM) if r["present"] else None
 pairs=[]; counts={"etched":0,"photon":0,"passed":0,
  "absent":0}
 for a in out:
  line=[]
  for b in out:
   if a["present"] and b["present"]:
    s=score(a["vec"],b["vec"]); counts[s["class"]]+=1
    line.append(s)
   else:
    counts["absent"]+=1
    line.append({"score":None,"class":"absent"})
  pairs.append(line)
 body={"schema":SCHEMA,"planes":list(PLANES),"dim":DIM,
  "rows":len(PLANES),"trits":len(PLANES)*DIM,
  "split_id":split_id,"gate":GATE,
  "present_mask":sum(1<<i for i,r in enumerate(out)
                     if r["present"]),
  "present":[r["plane"] for r in present],
  "absent":[r["plane"] for r in out if not r["present"]],
  "array":out,"mags_milli":[r["mag_milli"] for r in out],
  "packed_hex":"".join(r["i2s_hex"] for r in out),
  "packed_ms_hex":"".join(r["i2s_hex_ms"] for r in out),
  "packed_bytes":len(PLANES)*DIM//4,
  "fold":{"vec":fold,"i2s_hex":pack(fold),
          "agreement_milli":agree},
  "pairs":pairs,"pair_counts":counts,"pair_total":36,
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True,"float_bytes":0}
 close=seal(body)
 return {**body,"close":close[:16],"close_256":close}
def unpack_array(packed_hex,present_mask,mags,split_id):
 """Exact inverse of align() packed form. Absent rows
 must carry mag 0; measured zero row keeps its bit."""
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
  if mask>>i&1:
   rows.append(row(p,unpack(
    packed_hex[i*32:(i+1)*32]),mag,split_id))
  elif mag!=0: raise ValueError("absent_mag")
  elif unpack(packed_hex[i*32:(i+1)*32])!=[0]*DIM:
   raise ValueError("absent_row")
 return align(rows,split_id)
def seal(body):
 raw=json.dumps(body,sort_keys=True,
  separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()
def verify(a):
 if not isinstance(a,dict): return False
 body={k:v for k,v in a.items()
       if k not in ("close","close_256")}
 c=seal(body)
 return a.get("close_256")==c and a.get("close")==c[:16]
def audit():
 return {"schema":SCHEMA,"planes":list(PLANES),
  "legacy_order":list(LEGACY_ORDER),
  "legacy_to_canon":list(LEGACY_TO_CANON),
  "divergences":[
   "goldend/indexing.py PLANES stock/cad/media tail "
   "vs canonical media/cad/stock; remap by name",
   "corpus5445 domain is not plane; no row enters "
   "array without plane+split_id+mag_milli",
   "Flagstaff v1-v6 carry zero plane vectors; "
   "present_mask is candidate pore input, not wired",
   "desktop telemetry one untagged vec; array rows "
   "are per-plane tagged"],
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True}
def bench(n=400):
 """Synthetic labelled: rotating present planes."""
 n=_int(n,"n"); counts={"etched":0,"photon":0,
  "passed":0,"absent":0}; present_total=0
 for i in range(n):
  rows=[]
  for k,p in enumerate(PLANES):
   if (i+k)%4==0: continue
   v=[1 if (j+i+k)%3==0 else -1 if (j+k)%5==0
      else 0 for j in range(DIM)]
   rows.append(row(p,v,1000+i+k,"align218-synth"))
  a=align(rows,"align218-synth")
  present_total+=len(a["present"])
  for c in counts: counts[c]+=a["pair_counts"][c]
 body={"schema":SCHEMA,"n":n,"synthetic":True,
  "present_total":present_total,**counts,
  "pair_total":36*n,"train":False}
 return {**body,"close":seal(body)[:16]}
if __name__=="__main__":
 print(json.dumps(audit(),indent=1,sort_keys=True))
 print(json.dumps(bench(),sort_keys=True))
