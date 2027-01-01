# SPDX-License-Identifier: MIT
"""tab216 — desktop one-tab: modules, trit telemetry,
rails, research suite. JuniorHome slot1 hub, goldend
slot28 consumed never forked. One tab, no shell drift:
module cards, dim64 trit telemetry, MCE rails toggles,
profit-oracle research desk descriptive paper-only.
Pure, no I/O, integer milli, float refused. Gate-320
tie photon-held, Flagstaff 6-vote pore deny=held,
flags false sealed, JUNIOR_SVD=0, train=false,
weights absent, goldend bench not trained.
MIT, AS IS, not responsible."""
from __future__ import annotations
import hashlib, json
SCHEMA="desktop-tab/1"; GATE=-320; DIM=64
FLAGS={k:False for k in ("mint","socket","fetch",
 "model_pull","ue5_launch","ml_kem","train","parquet",
 "render","spawn","advice","executed","actuate")}
RAILS=("mce:temporals","mce:actives")
PIPES=("pack","corpus","inference","mem","scene","stock")
SECTIONS=("modules","telemetry","rails","research")
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int):
  raise ValueError(n)
 return v
def _trit(v):
 v=_int(v,"trit")
 if v not in (-1,0,1): raise ValueError("trit")
 return v
def module_card(slot,name,pin,state="absent"):
 slot=_int(slot,"slot")
 if not 1<=slot<=28: raise ValueError("slot")
 if pin not in ("live","gated","probe","archived"):
  raise ValueError("pin")
 if state not in ("ok","empty","unavailable","error",
                  "absent","stale"):
  raise ValueError("state")
 if not isinstance(name,str) or not name:
  raise ValueError("name")
 return {"id":f"mod:{slot}","kind":"module","slot":slot,
  "name":name,"pin":pin,"state":state,
  "label":f"{slot} {name} {pin} {state}"}
def telemetry(vec,mag_milli=0):
 """Dim64 trit telemetry: counts, zero milli, gate."""
 if not isinstance(vec,(list,tuple)) or len(vec)!=DIM:
  raise ValueError("dim64")
 v=[_trit(x) for x in vec]; mag=_int(mag_milli,"mag")
 pos=sum(1 for x in v if x==1)
 neg=sum(1 for x in v if x==-1); zero=DIM-pos-neg
 return {"kind":"telemetry","dim":DIM,"pos":pos,
  "neg":neg,"zero":zero,"zero_milli":zero*1000//DIM,
  "mag_milli":mag,"packed_bytes":DIM//4,
  "float_bytes":0,"weights_absent":True}
def score(a,b):
 if len(a)!=DIM or len(b)!=DIM: raise ValueError("dim64")
 a=[_trit(x) for x in a]; b=[_trit(x) for x in b]
 dot=sum(x*y for x,y in zip(a,b))
 ham=sum(abs(x-y) for x,y in zip(a,b))
 s=11*dot-9*ham
 return {"score":s,"dot":dot,"ham":ham,"gate":GATE,
  "class":"etched" if s>GATE else
          "photon" if s==GATE else "passed"}
def rail_elements(on=RAILS):
 on=tuple(on)
 for r in on:
  if r not in RAILS: raise ValueError("rail")
 return [{"id":f"rail:{r}","kind":"rail","rail":r,
  "on":r in on,"label":r} for r in RAILS]
def pipe_chips(counts=None):
 counts=counts or {}; out=[]
 for p in PIPES:
  c=counts.get(p,{})
  e=_int(c.get("etched",0),"etched")
  h=_int(c.get("photon",0),"photon")
  s=_int(c.get("passed",0),"passed")
  if min(e,h,s)<0: raise ValueError("count")
  out.append({"id":f"pipe:{p}","kind":"pipe","pipe":p,
   "etched":e,"photon":h,"passed":s,
   "scored":e+h+s,"label":f"{p} {e}/{h}/{s}"})
 return out
def research_desk(rows=()):
 """Descriptive consensus, paper only, abstain counts."""
 hit=miss=abstain=0
 for r in rows:
  if r not in ("hit","miss","abstain"):
   raise ValueError("row")
  hit+=r=="hit"; miss+=r=="miss"; abstain+=r=="abstain"
 scored=hit+miss+abstain
 return {"kind":"research","hit":hit,"miss":miss,
  "abstain":abstain,"scored":scored,
  "hit_milli":hit*1000//scored if scored else 0,
  "paper_only":True,"advice":False,"executed":False,
  "label":f"desk {hit}/{miss}/{abstain}"}
def tab(modules=(),vec=None,rails_on=RAILS,
        pipes=None,desk_rows=(),section="modules"):
 if section not in SECTIONS: raise ValueError("section")
 cards=[module_card(**m) if isinstance(m,dict) else m
        for m in modules]
 tel=telemetry(vec) if vec is not None else {
  "kind":"telemetry","dim":DIM,"state":"absent",
  "weights_absent":True,"float_bytes":0}
 body={"schema":SCHEMA,"tab":"desktop","one_tab":True,
  "section":section,"sections":list(SECTIONS),
  "modules":cards,"telemetry":tel,
  "rails":rail_elements(rails_on),
  "pipes":pipe_chips(pipes),
  "research":research_desk(desk_rows),
  "flags":dict(FLAGS),"junior_svd":0,"train":False,
  "weights_absent":True,"gate":GATE}
 body["close"]=close(body); return body
def apply(state,action):
 """Pure reducer: section/rail only, invalid refused."""
 if not isinstance(state,dict) or \
    state.get("schema")!=SCHEMA: raise ValueError("state")
 if not isinstance(action,dict): raise ValueError("action")
 op=action.get("op"); nxt=json.loads(json.dumps(state))
 if op=="section":
  s=action.get("section")
  if s not in SECTIONS: raise ValueError("section")
  nxt["section"]=s
 elif op=="rail":
  r=action.get("rail")
  if r not in RAILS: raise ValueError("rail")
  for e in nxt["rails"]:
   if e["rail"]==r: e["on"]=not e["on"]
 else: raise ValueError("op")
 nxt.pop("close",None); nxt["close"]=close(nxt)
 return nxt
def close(body):
 b={k:v for k,v in body.items() if k!="close"}
 raw=json.dumps(b,sort_keys=True,
  separators=(",",":")).encode()
 return hashlib.sha256(raw).hexdigest()[:16]
def bench(n=400):
 etched=photon=passed=0
 for i in range(n):
  a=[((i+j)%3)-1 for j in range(DIM)]
  b=[((i//7+j)%3)-1 for j in range(DIM)]
  c=score(a,b)["class"]
  etched+=c=="etched"; photon+=c=="photon"
  passed+=c=="passed"
 t=tab(modules=[{"slot":1,"name":"JuniorHome",
  "pin":"live","state":"ok"},
  {"slot":28,"name":"goldend","pin":"live",
   "state":"ok"}],vec=[0]*DIM,
  desk_rows=["hit","abstain"])
 return {"n":n,"etched":etched,"photon":photon,
  "passed":passed,"tab_close":t["close"],
  "close":close({"n":n,"etched":etched,
   "photon":photon,"passed":passed})}
if __name__=="__main__":
 print(json.dumps(bench(),sort_keys=True))
