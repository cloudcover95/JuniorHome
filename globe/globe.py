# SPDX-License-Identifier: MIT
"""globe213 — JuniorHome globe, SwiftUI rails, local layers.

Contextually dense, locally: operator-exported places
(KML/CSV/JSON records on disk) branch into a lat/lon cell
tree; the globe node renders counts/density, never tiles.
No fetch, no CDN, no map service, no personal list pulled:
a shared link is not data. Empty export = empty globe,
labelled. Names are local-only and stripped from payloads
and receipts by default; canonical record is integer
microdegrees. 3000 places is a capacity target, not data
held here. Goldend slot28 protocol consumed, JuniorHome
slot1 hub; gate-320 tie photon, Flagstaff pore, flags
false, JUNIOR_SVD=0, train=false, weights absent.
"""
from __future__ import annotations
import hashlib, json, math, re
SCHEMA="globe/1"; GATE=-320; HORIZON_MZ=2000; CAPACITY=3000
FLAGS={k:False for k in ("mint","socket","fetch","model_pull",
 "ue5_launch","ml_kem","train","parquet","render","spawn","tiles")}
KINDS=("want","been","home","work","camp","climb","food","fuel","other")
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int): raise ValueError(n)
 return v
def place(rec):
 """{lat_e6,lon_e6,kind?,weight_milli?} ints; name stripped."""
 if not isinstance(rec,dict): raise ValueError("record")
 extra=set(rec)-{"lat_e6","lon_e6","kind","weight_milli","name"}
 if extra: raise ValueError("field")
 lat=_int(rec.get("lat_e6"),"lat_e6"); lon=_int(rec.get("lon_e6"),"lon_e6")
 if not -90_000_000<=lat<=90_000_000: raise ValueError("lat")
 if not -180_000_000<=lon<180_000_000: raise ValueError("lon")
 kind=rec.get("kind","want")
 if kind not in KINDS: raise ValueError("kind")
 w=_int(rec.get("weight_milli",1000),"weight_milli")
 if not 0<w<=100000: raise ValueError("weight")
 return {"lat_e6":lat,"lon_e6":lon,"kind":kind,"weight_milli":w}
def parse_kml(text):
 """Local KML text -> places. Coordinates lon,lat[,alt].
 Placemarks without coordinates counted, never invented."""
 if not isinstance(text,str): raise ValueError("kml")
 marks=len(re.findall(r"<Placemark[\s>]",text))
 out=[]
 for m in re.finditer(r"<coordinates>(.*?)</coordinates>",text,re.S):
  for tok in m.group(1).split():
   p=tok.split(",")
   if len(p)<2: continue
   try: lon=float(p[0]); lat=float(p[1])
   except ValueError: continue
   out.append(place({"lat_e6":round(lat*1e6),
    "lon_e6":round(lon*1e6) if lon<180 else -180_000_000}))
 return {"placemarks":marks,"places":out,
  "empty":len(out)==0,"source":"local_kml","fetch":False}
def cell(lat_e6,lon_e6,level):
 """Integer cell at level: 2^level lon bins, half lat bins."""
 _int(level,"level")
 if not 0<=level<=12: raise ValueError("level")
 cols=1<<level; rows=max(1,cols//2)
 x=min(cols-1,(lon_e6+180_000_000)*cols//360_000_000)
 y=min(rows-1,(lat_e6+90_000_000)*rows//180_000_000)
 return (level,x,y)
def branch(places,level=5,leaf_cap=24):
 """Dense branch: cells sorted count desc, centroid e6,
 density milli of total, leaf indices capped (branch to
 places only at leaf, payload stays bounded at 3000+)."""
 ps=[place(p) for p in places]
 if len(ps)>100000: raise ValueError("capacity")
 _int(leaf_cap,"leaf_cap")
 groups={}
 for i,p in enumerate(ps):
  groups.setdefault(cell(p["lat_e6"],p["lon_e6"],level),[]).append(i)
 nodes=[]
 for (lv,x,y),idx in groups.items():
  n=len(idx)
  nodes.append({"cell":[lv,x,y],"count":n,
   "density_milli":n*1000//len(ps) if ps else 0,
   "lat_e6":sum(ps[i]["lat_e6"] for i in idx)//n,
   "lon_e6":sum(ps[i]["lon_e6"] for i in idx)//n,
   "weight_milli":sum(ps[i]["weight_milli"] for i in idx),
   "kinds":{k:sum(1 for i in idx if ps[i]["kind"]==k)
    for k in KINDS if any(ps[i]["kind"]==k for i in idx)},
   "leaf":idx[:leaf_cap],"leaf_truncated":max(0,n-leaf_cap)})
 nodes.sort(key=lambda d:(-d["count"],d["cell"]))
 return {"level":level,"total":len(ps),"cells":len(nodes),
  "nodes":nodes,"capacity_target":CAPACITY,
  "over_capacity_target":len(ps)>CAPACITY}
def project(lat_e6,lon_e6,center_lat_e6=0,center_lon_e6=0):
 """Orthographic globe milli x/y/z; z>0 visible hemisphere.
 Display math only, quantized ints, never in seals."""
 la=math.radians(lat_e6/1e6); lo=math.radians((lon_e6-center_lon_e6)/1e6)
 ca=math.radians(center_lat_e6/1e6)
 x=math.cos(la)*math.sin(lo)
 y=math.cos(ca)*math.sin(la)-math.sin(ca)*math.cos(la)*math.cos(lo)
 z=math.sin(ca)*math.sin(la)+math.cos(ca)*math.cos(la)*math.cos(lo)
 return {"x_milli":round(x*1000),"y_milli":round(y*1000),
  "z_milli":round(z*1000),"visible":z>0}
def node(places,level=5,center_lat_e6=0,center_lon_e6=0):
 """Globe UI node payload: dense nodes, no names, no tiles."""
 b=branch(places,level)
 return {"schema":SCHEMA,"total":b["total"],"cells":b["cells"],
  "level":level,"center":[center_lat_e6,center_lon_e6],
  "nodes":[{**{k:n[k] for k in ("cell","count","density_milli",
    "lat_e6","lon_e6","kinds","leaf_truncated")},
    **project(n["lat_e6"],n["lon_e6"],center_lat_e6,center_lon_e6)}
   for n in b["nodes"]],
  "empty":b["total"]==0,"names_in_payload":False,
  "tiles":False,"cdn":False,"fetch":False,"flags":FLAGS}
def score(a,b):
 if len(a)!=64 or len(b)!=64: raise ValueError("dim64")
 return 11*sum(x*y for x,y in zip(a,b))-9*sum(abs(x-y) for x,y in zip(a,b))
def receipt(places,query,votes,level=5,prev="0"*16):
 b=branch(places,level); trits=[0]*64
 for i,n in enumerate(b["nodes"][:64]):
  trits[i]=1 if n["density_milli"]>=50 else (-1 if n["count"]==1 else 0)
 sc=score(query,trits)
 state="etched" if sc>GATE else ("photon" if sc==GATE else "passed")
 keys=("manifest_complete","hashes_verified","plane_private",
  "no_pull_required","portal_registerable","operator_present")
 pore=all(votes.get(k) is True for k in keys)
 body={"schema":SCHEMA,"prev":prev,"score":sc,"state":state,
  "held":not pore,"total":b["total"],"cells":b["cells"],
  "top_density_milli":b["nodes"][0]["density_milli"] if b["nodes"] else 0,
  "flags":FLAGS,"junior_svd":0,"weights_absent":True,
  "horizon_mz":HORIZON_MZ,"protocol":"goldend-osai-omega/1",
  "slot":1,"pin":"live","names_in_receipt":False}
 body["close"]=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]
 return body
def layers(spec,level=5,center_lat_e6=0,center_lon_e6=0):
 """Multi-layer local globe: {layer_id: places}.
 Layer ids are generic slugs chosen by operator locally;
 display names, list links and place names never enter
 payload. Each layer branches alone; combined node is
 density across layers. Personal layers stay on device:
 this function is pure, no I/O, no fetch."""
 if not isinstance(spec,dict) or not spec: raise ValueError("layers")
 if len(spec)>16: raise ValueError("layers")
 out={}; allp=[]
 for lid,places in sorted(spec.items()):
  if not isinstance(lid,str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}",lid):
   raise ValueError("layer_id")
  if not isinstance(places,list): raise ValueError("places")
  ps=[place(x) for x in places]; allp+=ps
  out[lid]=node(ps,level,center_lat_e6,center_lon_e6)
 return {"schema":SCHEMA,"layers":out,
  "combined":node(allp,level,center_lat_e6,center_lon_e6),
  "layer_ids":sorted(out),"names_in_payload":False,
  "personal_data_in_payload":False,"tiles":False,
  "cdn":False,"fetch":False,"flags":FLAGS}

def bench(n=400):
 etched=photon=passed=held=0; last=None; q=[1]*8+[0]*56
 v={k:True for k in ("manifest_complete","hashes_verified",
  "plane_private","no_pull_required","portal_registerable",
  "operator_present")}
 for i in range(n):
  # synthetic dense clusters, labelled; capacity shape 3000
  ps=[{"lat_e6":(((j%8)*20+i)%170-85)*1_000_000,
       "lon_e6":(((j%8)*40+i)%350-175)*1_000_000,
       "kind":KINDS[j%len(KINDS)]} for j in range(64)]
  vv=dict(v); vv["operator_present"]=i%10!=9
  r=receipt(ps,q,vv,prev=(last or "0"*16)); last=r["close"]
  held+=r["held"]; etched+=r["state"]=="etched"
  photon+=r["state"]=="photon"; passed+=r["state"]=="passed"
 cap=branch([{"lat_e6":(j%170-85)*1_000_000,
  "lon_e6":(j%350-175)*1_000_000} for j in range(CAPACITY)])
 return {"schema":SCHEMA,"synthetic":True,"n":n,"etched":etched,
  "photon":photon,"passed":passed,"held":held,"close":last,
  "capacity_places":cap["total"],"capacity_cells":cap["cells"],
  "flags":FLAGS,"junior_svd":0,"weights_absent":True}
if __name__=="__main__": print(json.dumps(bench(),sort_keys=True))
