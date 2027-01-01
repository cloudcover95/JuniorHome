# SPDX-License-Identifier: MIT
"""ui214 — globe node x branch UI, rails x pipes.

Enhances globe213 node/layers payloads into a UI element
tree: nodes (cells), branches (parent edges, expandable),
rails (MCE strand-qualified temporals/actives toggles),
pipes (pack/corpus/inference/mem/scene/stock etch chips).
Pure reducer for select/expand/rotate/level/toggles; no
I/O, no fetch, no tiles, no names, no personal data —
labels are counts and cell ids only. JuniorHome slot1
hub, goldend slot28 consumed; gate-320 tie photon-held,
Flagstaff pore, flags false, JUNIOR_SVD=0, train=false,
weights absent. MIT, AS IS, not responsible.
"""
from __future__ import annotations
import hashlib, json, math, re
SCHEMA="globe-ui/1"; GATE=-320
FLAGS={k:False for k in ("mint","socket","fetch","model_pull",
 "ue5_launch","ml_kem","train","parquet","render","spawn","tiles")}
RAILS=("mce:temporals","mce:actives")
PIPES=("pack","corpus","inference","mem","scene","stock")
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int): raise ValueError(n)
 return v
def _cell(c):
 if not isinstance(c,(list,tuple)) or len(c)!=3: raise ValueError("cell")
 lv,x,y=(_int(v,"cell") for v in c)
 if not 0<=lv<=12 or x<0 or y<0: raise ValueError("cell")
 return [lv,x,y]
def node_id(cell): lv,x,y=_cell(cell); return f"n:{lv}/{x}/{y}"
def parent(cell):
 lv,x,y=_cell(cell)
 return None if lv==0 else [lv-1,x//2,y//2]
def node_elements(payload,selected=None,expanded=()):
 """Node UI elements from a globe/1 node payload."""
 if not isinstance(payload,dict) or payload.get("schema")!="globe/1":
  raise ValueError("payload")
 sel=node_id(selected) if selected else None
 exp={node_id(c) for c in expanded}
 vis=sorted((n for n in payload.get("nodes",[]) if n.get("visible")),
  key=lambda n:(-n["density_milli"],n["cell"]))
 focus={node_id(n["cell"]):i for i,n in enumerate(vis)}
 out=[]
 for n in payload.get("nodes",[]):
  nid=node_id(n["cell"]); d=_int(n["density_milli"],"density")
  out.append({"id":nid,"kind":"node","cell":_cell(n["cell"]),
   "count":_int(n["count"],"count"),"density_milli":d,
   "radius_milli":2000+10*math.isqrt(max(0,d)*1000),
   "ring_milli":1000 if nid==sel else 0,
   "x_milli":n["x_milli"],"y_milli":n["y_milli"],
   "state":"visible" if n.get("visible") else "culled",
   "selected":nid==sel,"expanded":nid in exp,
   "focus_index":focus.get(nid,-1),
   "badge_truncated":_int(n.get("leaf_truncated",0),"leaf"),
   "label":f"cell {n['cell'][0]}/{n['cell'][1]}/{n['cell'][2]}"
           f" count {n['count']}"})
 return out
def branch_elements(payload,expanded=()):
 """Branch edges: parent cell -> node, aggregated."""
 exp={node_id(c) for c in expanded}; groups={}
 for n in payload.get("nodes",[]):
  p=parent(n["cell"])
  if p is None: continue
  g=groups.setdefault(node_id(p),{"id":f"b:{node_id(p)}",
   "kind":"branch","parent":p,"children":[],"count":0,
   "expanded":node_id(p) in exp})
  g["children"].append(node_id(n["cell"])); g["count"]+=n["count"]
 out=sorted(groups.values(),key=lambda g:(-g["count"],g["id"]))
 for g in out: g["children"].sort()
 return out
def rail_elements(state=None):
 """MCE rails: strand-qualified only, bare refused."""
 state=state or {}
 extra=set(state)-set(RAILS)
 if extra: raise ValueError("rail")  # bare "mce" lands here
 return [{"id":f"rail:{r}","kind":"rail","strand":r,
  "on":state.get(r,True) is True} for r in RAILS]
def pipe_elements(counts=None):
 """Etch pipe chips; denominators honest, tie photon."""
 counts=counts or {}
 if set(counts)-set(PIPES): raise ValueError("pipe")
 out=[]
 for p in PIPES:
  c=counts.get(p,{})
  if set(c)-{"etched","photon","passed","held"}:
   raise ValueError("pipe_count")
  e={k:_int(c.get(k,0),k) for k in ("etched","photon","passed","held")}
  if min(e.values())<0: raise ValueError("pipe_count")
  out.append({"id":f"pipe:{p}","kind":"pipe","pipe":p,**e,
   "scored":e["etched"]+e["photon"]+e["passed"],"gate":GATE})
 return out
def default_state():
 return {"selected":None,"expanded":[],"level":5,
  "center":[0,0],"rails":{r:True for r in RAILS},
  "layers_on":[]}
def apply(state,action):
 """Pure UI reducer. Returns new state; input untouched."""
 if not isinstance(state,dict) or not isinstance(action,dict):
  raise ValueError("action")
 s=json.loads(json.dumps(state)); op=action.get("op")
 if op=="select": s["selected"]=_cell(action["cell"])
 elif op=="clear_select": s["selected"]=None
 elif op in ("expand","collapse"):
  c=_cell(action["cell"]); ex=[_cell(e) for e in s["expanded"]]
  if op=="expand" and c not in ex: ex.append(c)
  if op=="collapse": ex=[e for e in ex if e!=c]
  s["expanded"]=sorted(ex)
 elif op=="toggle_rail":
  r=action.get("rail")
  if r not in RAILS: raise ValueError("rail")
  s["rails"][r]=not s["rails"].get(r,True)
 elif op=="set_level":
  lv=_int(action.get("level"),"level")
  if not 0<=lv<=12: raise ValueError("level")
  s["level"]=lv; s["selected"]=None; s["expanded"]=[]
 elif op=="rotate":
  lat=_int(action.get("lat_e6"),"lat"); lon=_int(action.get("lon_e6"),"lon")
  if not -90_000_000<=lat<=90_000_000: raise ValueError("lat")
  if not -180_000_000<=lon<180_000_000: raise ValueError("lon")
  s["center"]=[lat,lon]
 elif op=="toggle_layer":
  lid=action.get("layer")
  if not isinstance(lid,str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}",lid):
   raise ValueError("layer")
  on=s["layers_on"]
  s["layers_on"]=sorted(set(on)-{lid}) if lid in on else sorted(on+[lid])
 else: raise ValueError("op")
 return s
def panel(payload,state=None,pipe_counts=None):
 """Assembled element tree for SwiftUI/HTML renderers."""
 s=state or default_state()
 nodes=node_elements(payload,s.get("selected"),s.get("expanded",()))
 detail=next((n for n in nodes if n["selected"]),None)
 lv=payload.get("level",s.get("level",5))
 return {"schema":SCHEMA,
  "header":{"total":payload.get("total",0),
   "cells":payload.get("cells",0),"level":lv,
   "empty":payload.get("total",0)==0},
  "breadcrumb":[{"level":i,"id":f"level:{i}"} for i in range(lv+1)],
  "nodes":nodes,"branches":branch_elements(payload,s.get("expanded",())),
  "rails":rail_elements(s.get("rails")),
  "pipes":pipe_elements(pipe_counts),"detail":detail,
  "center":s.get("center",[0,0]),
  "names_in_payload":False,"personal_data_in_payload":False,
  "tiles":False,"cdn":False,"fetch":False,"flags":FLAGS,
  "junior_svd":0,"weights_absent":True}
def receipt(payload,state,pipe_counts=None,prev="0"*16):
 p=panel(payload,state,pipe_counts)
 body={"schema":SCHEMA,"prev":prev,
  "nodes":len(p["nodes"]),"branches":len(p["branches"]),
  "visible":sum(n["state"]=="visible" for n in p["nodes"]),
  "selected":p["detail"]["id"] if p["detail"] else None,
  "pipe_scored":sum(x["scored"] for x in p["pipes"]),
  "flags":FLAGS,"junior_svd":0,"weights_absent":True,
  "slot":1,"pin":"live","names_in_receipt":False}
 body["close"]=hashlib.sha256(
  json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]
 return body
def _synthetic(i):
 nodes=[]
 for j in range(32):
  nodes.append({"cell":[5,(j*7+i)%32,(j*3+i)%16],
   "count":(j%9)+1,"density_milli":((j%9)+1)*30,
   "lat_e6":0,"lon_e6":0,"x_milli":j*10-160,"y_milli":j*5-80,
   "z_milli":500,"visible":j%4!=3,"leaf_truncated":j%3})
 return {"schema":"globe/1","total":sum(n["count"] for n in nodes),
  "cells":len(nodes),"level":5,"center":[0,0],"nodes":nodes,
  "empty":False}
def bench(n=400):
 last=None; sel=exp=0
 for i in range(n):
  s=default_state(); pay=_synthetic(i)
  s=apply(s,{"op":"select","cell":pay["nodes"][i%32]["cell"]})
  s=apply(s,{"op":"expand","cell":parent(pay["nodes"][0]["cell"])})
  if i%10==9: s=apply(s,{"op":"toggle_rail","rail":RAILS[0]})
  r=receipt(pay,s,{"scene":{"etched":i%7,"photon":1,"passed":2}},
   prev=last or "0"*16); last=r["close"]
  sel+=r["selected"] is not None; exp+=r["branches"]>0
 return {"schema":SCHEMA,"synthetic":True,"n":n,"selected":sel,
  "branched":exp,"close":last,"flags":FLAGS,"junior_svd":0,
  "weights_absent":True}
if __name__=="__main__": print(json.dumps(bench(),sort_keys=True))
