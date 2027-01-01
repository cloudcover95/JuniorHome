# SPDX-License-Identifier: MIT
"""edge210 — JuniorHome edge-native: MCE x protocol x MCP.

Answer, codified: C11 core, Python shell. JuniorHome
(slot1) is the hub, not the protocol: goldend (slot28,
registry 28/22) is consumed, never forked. Edge-native
means a stranger clones, runs, tests, verifies offline:
no account, no cloud, no CDN, no Docker default, no
weights, no download. Native inputs (GPIO/I2C/SPI/UART/
PWM/USB-C PD rails, CAN FD, sensors) enter as integer
milli records -> MCE strand-qualified temporals/actives
-> trit dim64 packet, magnitude milli outside -> scorer
11*dot-9*ham gate-320 tie photon-held -> Flagstaff
6-vote pore deny=held -> close-linked receipt.

Hot path compiles down, in rung order, each rung only
after bit-exact parity vs this Python oracle + crash-
safe probe (absent=skip_absent, never crash, never
silent fallback): trit pack -> scorer/gate raw buffer
-> MCP/MCE hardening -> watts (operator-measured only).
Integer milli end to end; float refused at the packet
boundary, never in seals/gates. MCP is stdio first (no
socket); loopback 127.0.0.1 only if HTTP, never 0.0.0.0,
docker.sock refused. Tools read-only by default; any
write/actuate tool is a structured-action packet behind
the pore, packet_only until operator word. BYOM model
proposes, deterministic engine executes; weights absent
degrades Track C labelled, never stale-as-live.

Open-source bar: MIT vendored only; Apache/noncommercial
culled; GPL/LGPL (Blender/OpenSCAD/EtherCAT stacks)
operator separate process, never vendored/imported/
spawned. 45W deny-not-trim, rate 0.05, offline first,
6M hard tier no weights, 3B/4B BYOM optional, 12B+
offline teacher. Flags false sealed. JUNIOR_SVD=0.
Goldend bench protocol, not trained, not future-proof.
Hardware/watts unproven here: labelled, never claimed.
"""
from __future__ import annotations
import hashlib, json
SCHEMA="edge/1"; GATE=-320; HORIZON_MZ=2000; SLOT=1
FLAGS={k:False for k in ("mint","socket","fetch","model_pull",
 "ue5_launch","ml_kem","train","actuate","spawn","render")}
LAYERS={
 "native_inputs":"gpio_i2c_spi_uart_pwm_usbc_pd_canfd_sensors_milli",
 "mce":"temporals_actives_strand_qualified_bare_refused",
 "c11_core":"trit_pack_scorer_gate_parity_vs_python_oracle",
 "python_shell":"stdlib_orchestration_ui_ledger_no_io_in_core",
 "protocol":"goldend_slot28_consumed_never_forked",
 "mcp":"stdio_first_readonly_tools_pore_gated_writes",
 "ui":"single_file_zero_cdn_weights_absent_shown"}
# component -> class. Unknown refused, never guessed.
CLASSES={
 "c11_scorer":"edge_native","c11_trit_pack":"edge_native",
 "python_stdlib_shell":"edge_native","mcp_stdio":"edge_native",
 "mce_temporals":"edge_native","mce_actives":"edge_native",
 "loopback_ui":"edge_native","mit_vendored":"edge_native",
 "blender_gpl":"operator_external","openscad_gpl":"operator_external",
 "ethercat_gpl":"operator_external","byom_weights":"operator_external",
 "apache_vendored":"culled","noncommercial":"culled",
 "cdn_asset":"refused","bind_0000":"refused",
 "docker_sock":"refused","docker_default":"refused",
 "svd_hot_path":"divergent","float_hot_path":"divergent",
 "mcp_socket_default":"divergent","account_required":"divergent"}
ROADMAP=( # id, state, proof gate; done=0, nothing closes on claim
 ("c11_scorer_parity","absent","bit_exact_vs_oracle_dim64"),
 ("c11_trit_pack","absent","gaia_0x24_roundtrip_parity"),
 ("probe_absent_skip","candidate","absent_native_skip_never_crash"),
 ("mcp_stdio_tools","absent","readonly_manifest_exact_unknown_refused"),
 ("mcp_pore_writes","absent","deny_held_packet_only_receipt"),
 ("ui194_wire","staged","js_mime_modern_pair_routes_live"),
 ("native_rails_hw","absent","operator_hw_present_wired_labelled"),
 ("watts_m4","held_cloud","operator_powermetrics_labelled"),
 ("debloat_seals","absent","archive_index_never_delete"),
 ("release_cut","absent","one_command_clone_run_test_offline"))
def classify(name):
 if name not in CLASSES: raise ValueError("unknown")
 return CLASSES[name]
def _int(v,n):
 if isinstance(v,bool) or not isinstance(v,int): raise ValueError(n)
 return v
def packet(records):
 """Native milli records -> MCE strands + trit packet.
 Record: {rail, strand, milli}; strand temporals|actives."""
 temp=[]; act={}; trits=[0]*64; mag=0
 for i,r in enumerate(records):
  if set(r)!={"rail","strand","milli"}: raise ValueError("record")
  if r["strand"] not in ("temporals","actives"): raise ValueError("strand")
  _int(r["milli"],"milli"); mag=max(mag,abs(r["milli"]))
  if r["strand"]=="temporals": temp.append(r["milli"])
  else: act[r["rail"]]=r["milli"]
  if i<64: trits[i]=1 if r["milli"]>500 else (-1 if r["milli"]<-500 else 0)
 return {"mce:temporals":temp,"mce:actives":act,"trits":trits,
  "magnitude_milli":mag,"track":"C_deterministic"}
def score(a,b):
 if len(a)!=64 or len(b)!=64: raise ValueError("dim64")
 return 11*sum(x*y for x,y in zip(a,b))-9*sum(abs(x-y) for x,y in zip(a,b))
def receipt(records,query,votes,prev="0"*16,watts_milli=0):
 _int(watts_milli,"watts")
 pk=packet(records); sc=score(query,pk["trits"])
 state="etched" if sc>GATE else ("photon" if sc==GATE else "passed")
 keys=("manifest_complete","hashes_verified","plane_private",
  "no_pull_required","portal_registerable","operator_present")
 pore=all(votes.get(k) is True for k in keys)
 held=(not pore) or watts_milli>45000  # 45W deny, never trim
 body={"schema":SCHEMA,"slot":SLOT,"prev":prev,"score":sc,
  "state":state,"held":held,"packet_only":True,
  "magnitude_milli":pk["magnitude_milli"],"layers":LAYERS,
  "roadmap_done":0,"roadmap_items":len(ROADMAP),"flags":FLAGS,
  "junior_svd":0,"weights_absent":True,"hardware_present":False,
  "watts_measured":False,"horizon_mz":HORIZON_MZ,
  "mcp":"stdio_first","protocol":"goldend-osai-omega/1"}
 body["close"]=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]
 return body
def bench(n=400):
 rails=("gpio","i2c","spi","uart","pwm","usbc_pd","canfd","sensor")
 etched=photon=passed=held=0; last=None
 q=[1 if i%2==0 else -1 for i in range(64)]
 v={k:True for k in ("manifest_complete","hashes_verified","plane_private",
  "no_pull_required","portal_registerable","operator_present")}
 for i in range(n):
  mode=i%4  # 0,1 correlated etched; 2 anti passed; 3 sparse etched
  recs=[{"rail":rails[(i+j)%8],
   "strand":"temporals" if j%2==0 else "actives",
   "milli":(q[j]*900 if mode<2 else
            -q[j]*900 if mode==2 else
            q[j]*900 if j%4==0 else 0)} for j in range(64)]
  r=receipt(recs,q,v,prev=(last or "0"*16),
   watts_milli=46000 if i%10==9 else 12000)
  last=r["close"]; held+=r["held"]
  etched+=r["state"]=="etched"; photon+=r["state"]=="photon"
  passed+=r["state"]=="passed"
 return {"schema":SCHEMA,"synthetic":True,"n":n,"etched":etched,
  "photon":photon,"passed":passed,"held":held,"close":last,
  "roadmap_done":0,"flags":FLAGS,"junior_svd":0,
  "weights_absent":True}
if __name__=="__main__": print(json.dumps(bench(),sort_keys=True))
