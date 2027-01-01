# SPDX-License-Identifier: MIT
"""plane217 — JuniorHome full-stack plane-vector audit.
Planes os/vault/notes/media/cad/stock. A plane vector is
lost when plane identity, dim64 trit row, pos/neg bitplanes,
or magnitude milli fails to cross a layer: dataset ->
corpus record -> scorer/gate -> Flagstaff pore ->
inference record -> desktop telemetry. Measured census
below; audit only, nothing wired, candidates never
defaults. Pure, no I/O, integer milli, float refused.
Gate-320 tie photon-held, flags false sealed,
JUNIOR_SVD=0, train=false, weights absent, goldend
bench protocol not trained/future-proof.
MIT, AS IS, not responsible."""
from __future__ import annotations
import hashlib, json
SCHEMA="plane-audit/1"; GATE=-320; DIM=64
PLANES=("os","vault","notes","media","cad","stock")
FLAGS={k:False for k in ("mint","socket","fetch",
 "model_pull","ue5_launch","ml_kem","train","parquet",
 "render","spawn","advice","executed","actuate")}
# Measured here 2027-01-01: goldend ecosystem MODULE_MAP
# 151 mapped; plane_interp127 DATASETS 6; corpus5445
# fields; core.flagstaff_votes v1-v6; kernel/runtimes/*.
MODULES={"os":113,"vault":13,"notes":7,"media":9,
 "cad":6,"stock":3}
DATASETS={"os":1,"vault":1,"notes":3,"media":0,
 "cad":0,"stock":1}
ANCHOR={"os":0,"vault":0,"notes":1,"media":0,"cad":0,
 "stock":0}  # anchor-eligible datasets per plane
VOTES=("v1_protocol_id","v2_rate_005",
 "v3_safety_flags_locked","v4_loopback_127_only",
 "v5_pack_bytes_valid","v6_structured_note")
LOST=(
 ("pore","all","Flagstaff v1-v6 are protocol/rate/"
  "flags/loopback/pack/note; zero plane vectors enter "
  "the pore despite across-six-planes contract"),
 ("dataset","media","no registered dataset, no anchor"),
 ("dataset","cad","no registered dataset, no anchor"),
 ("dataset","vault","WikiText incomplete, not anchor"),
 ("dataset","stock","finance lakes frozen, not anchor"),
 ("dataset","os","ledger sealed, not anchor"),
 ("corpus","all","corpus5445 carries domain not plane; "
  "plane identity absent every record"),
 ("corpus","all","gamma scale/magnitude milli absent; "
  "unrecoverable from i2s_hex"),
 ("corpus","all","pos/neg bitplane masks absent; "
  "recoverable by i2s decode, labelled"),
 ("runtime","all","six plane runtimes status-only; "
  "receipt vector from static signal text, plane data "
  "never enters"),
 ("runtime","media","media runtime reads notes dir; "
  "scene/frame data absent"),
 ("record","all","inference run record has no plane, "
  "vector id, packed row, or masks; provenance lost"),
 ("telemetry","all","desktop one-tab telemetry is one "
  "untagged dim64 vec; per-plane rows absent"),
 ("corpus","media","Land/Sea/goldend zero corpus "
  "records; landsea_sim traces are not repo vectors"),
)
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int):
  raise ValueError(n)
 return v
def _trit(v):
 v=_int(v,"trit")
 if v not in (-1,0,1): raise ValueError("trit")
 return v
def census():
 tot=sum(MODULES.values())
 return {"schema":SCHEMA,"modules":dict(MODULES),
  "total":tot,"os_milli":MODULES["os"]*1000//tot,
  "datasets":dict(DATASETS),"anchor":dict(ANCHOR),
  "planes_no_dataset":[p for p in PLANES
   if DATASETS[p]==0],
  "planes_no_anchor":[p for p in PLANES
   if ANCHOR[p]==0],
  "votes":list(VOTES),"plane_votes":0}
def audit():
 rows=[{"layer":l,"plane":p,"lost":w} for l,p,w in LOST]
 return {"schema":SCHEMA,"census":census(),"lost":rows,
  "lost_count":len(rows),"flags":dict(FLAGS),
  "junior_svd":0,"train":False,"weights_absent":True}
def vector_record(plane,vec,mag_milli,split_id):
 """Proposed crossing record: nothing dropped."""
 if plane not in PLANES: raise ValueError("plane")
 if not isinstance(vec,(list,tuple)) or len(vec)!=DIM:
  raise ValueError("dim64")
 v=[_trit(x) for x in vec]; mag=_int(mag_milli,"mag")
 if mag<0: raise ValueError("mag")
 if not isinstance(split_id,str) or not split_id:
  raise ValueError("split_id")
 pos=sum(1<<i for i,x in enumerate(v) if x==1)
 neg=sum(1<<i for i,x in enumerate(v) if x==-1)
 return {"schema":SCHEMA,"plane":plane,"dim":DIM,
  "pos_mask":pos,"neg_mask":neg,
  "pos":bin(pos).count("1"),"neg":bin(neg).count("1"),
  "zero":DIM-bin(pos).count("1")-bin(neg).count("1"),
  "mag_milli":mag,"split_id":split_id,"gate":GATE,
  "float_bytes":0,"weights_absent":True}
def score(a,b):
 if len(a)!=DIM or len(b)!=DIM: raise ValueError("dim64")
 a=[_trit(x) for x in a]; b=[_trit(x) for x in b]
 dot=sum(x*y for x,y in zip(a,b))
 ham=sum(abs(x-y) for x,y in zip(a,b)); s=11*dot-9*ham
 return {"score":s,"dot":dot,"ham":ham,"gate":GATE,
  "class":"etched" if s>GATE else
  "photon" if s==GATE else "passed"}
def seal(body):
 raw=json.dumps(body,sort_keys=True,
  separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()
def bench(n=400):
 """Synthetic labelled: per-plane rows vs os query."""
 n=_int(n,"n"); counts={"etched":0,"photon":0,
  "passed":0}; per={p:0 for p in PLANES}
 q=[1 if i%3 else -1 for i in range(DIM)]
 for i in range(n):
  p=PLANES[i%6]; per[p]+=1
  v=[q[j] if (j+i)%5 else 0 for j in range(DIM)]
  r=vector_record(p,v,1000+i,"plane217-synth")
  counts[score(v,q)["class"]]+=1
 body={"schema":SCHEMA,"n":n,"synthetic":True,
  "per_plane":per,**counts,"lost":len(LOST),
  "train":False}
 return {**body,"close":seal(body)[:16]}
if __name__=="__main__":
 print(json.dumps(audit(),indent=1,sort_keys=True))
 print(json.dumps(bench(),sort_keys=True))
