"""JuniorLLM within JuniorOSAI: 4B side-training engine clone.

Goldends: local-first directive agent/swarm protocol.
goldend-osai-omega/1 rate 0.05 flags false loopback, no model_pull.
Corpus manifest -> STE train (ports/train) -> checkpoint seal ->
web3node inference adapter -> receipt chain -> contextual recursion
(depth cap + drift ham stop) feeding next corpus capture.
"""
from __future__ import annotations
import hashlib, json, math
from pathlib import Path

PROTOCOL="goldend-osai-omega/1"; RATE=0.05; BIND="127.0.0.1"
FLAGS={"mint":False,"socket":False,"fetch":False,"model_pull":False,"ue5_launch":False,"ml_kem":False}
MAX_DEPTH=3; DRIFT_HAM_STOP=8  # trits differing vs prev pack; stop recursion beyond

def canonical_close(prev,pack_hex,note):
    return hashlib.sha256(f"{prev}|{pack_hex}|{note}".encode()).hexdigest()[:16]

def receipt(note,prev="0"*16,pack_hex="",depth=0):
    note=f"juniorllm depth={depth} {note}"
    return {"protocol":PROTOCOL,"rate":RATE,"bind":BIND,"flags":dict(FLAGS),
            "prev":prev,"pack_hex":pack_hex,"note":note,"depth":depth,
            "close":canonical_close(prev,pack_hex,note)}

def verify_chain(rows):
    prev="0"*16
    for r in rows:
        if r["prev"]!=prev or r["close"]!=canonical_close(r["prev"],r["pack_hex"],r["note"]): return False
        prev=r["close"]
    return True

def consume_corpus(manifest_path,jsonl_path=None,limit_chars=200_000):
    man=json.loads(Path(manifest_path).read_text())
    assert man["protocol"]==PROTOCOL and not any(man["flags"].values())
    text=""
    if jsonl_path and Path(jsonl_path).exists():
        for line in Path(jsonl_path).open():
            r=json.loads(line); text+=r.get("snippet","") or r.get("path","")+"\n"
            if len(text)>=limit_chars: break
    if not text:  # manifest-only fallback: paths+domains as corpus
        text="\n".join(f"{r['domain']} {r['path']}" for r in man.get("records",[]))
    tokens=[b%512 for b in text[:limit_chars].encode()]
    return {"manifest_files":man["files"],"tokens_est":man["tokens_est"],
            "aggregate":man["aggregate_sha256"],"domains":man["domains"],
            "byte_tokens":tokens,"chars":len(text[:limit_chars])}

def train_smoke(corpus,out_dir,steps=12):
    import numpy as np
    from ports.fwd.ref import ModelConfig
    from ports.train.trainer import train_loop
    toks=np.array(corpus["byte_tokens"],dtype=np.int64)
    if len(toks)<4096: toks=np.tile(toks,4096//max(1,len(toks))+1)
    split=int(len(toks)*0.9)
    cfg=ModelConfig(vocab_size=512,dim=128,n_layers=4,n_heads=4,n_kv_heads=2,ffn_dim=352)
    s=train_loop(cfg,toks[:split],toks[split:],out_dir,max_steps=steps,max_seconds=120,
                 batch_size=4,seq_len=128,eval_every=max(1,steps//2),ckpt_every=steps)
    return s

def seal_checkpoint(out_dir,prev="0"*16,depth=0):
    p=Path(out_dir)/"latest.npz"; h=hashlib.sha256(p.read_bytes()).hexdigest()
    return {"sha256":h,"bytes":p.stat().st_size,
            "receipt":receipt(f"checkpoint seal {h[:16]}",prev,h[:32],depth)}

def web3node_adapter(trits):
    """Dual I2S via web3node trit_cache; gaia internal, MS export."""
    try:
        from web3node.trit_cache import pack_hex,pack_trits,translate_packed
        import numpy as np
        m=np.array([trits],dtype=np.int8)
        gaia=pack_hex(m,mode="gaia"); ms=pack_hex(m,mode="ms")
        back=translate_packed(pack_trits(m,mode="ms"),"ms","gaia")[4:].hex()
        return {"gaia_hex":gaia,"ms_hex":ms,"ms_to_gaia":back,"parity":back==gaia,
                "mce":"web3node/mce_node.py","viewports":"web3node/inference_viewports.py"}
    except Exception as e:
        return {"error":type(e).__name__,"parity":False}

def drift_ham(a_hex,b_hex):
    a,b=bytes.fromhex(a_hex),bytes.fromhex(b_hex)
    return sum(bin(x^y).count("1") for x,y in zip(a,b))+8*abs(len(a)-len(b))

def recursion_step(chain,pack_hex,depth,prev_pack=None):
    """Contextual recursion guard: depth cap + drift stop (like-for-like packs)."""
    if depth>=MAX_DEPTH: return {"continue":False,"reason":"depth_cap","depth":depth}
    if prev_pack:
        d=drift_ham(prev_pack,pack_hex or "00")
        if d>DRIFT_HAM_STOP*max(1,len(pack_hex)//2):
            return {"continue":False,"reason":"drift_ham_stop","drift":d,"depth":depth}
    else: d=0
    row=receipt("recursion corpus feed",chain[-1]["close"] if chain else "0"*16,pack_hex,depth)
    return {"continue":True,"drift":d,"row":row,"depth":depth}

def run(manifest,jsonl,out_dir,steps=12):
    corpus=consume_corpus(manifest,jsonl)
    summary=train_smoke(corpus,out_dir,steps)
    seal=seal_checkpoint(out_dir)
    adapter=web3node_adapter([0,1,-1,0,1,1,-1,0])
    chain=[seal["receipt"]]
    rec=recursion_step(chain,adapter.get("gaia_hex",""),depth=1,prev_pack=adapter.get("gaia_hex",""))
    if rec["continue"]: chain.append(rec["row"])
    return {"protocol":PROTOCOL,"flags":FLAGS,"bind":BIND,
            "corpus":{k:v for k,v in corpus.items() if k!="byte_tokens"},
            "train":{k:summary[k] for k in ("param_count","steps_completed","tokens_seen","best_val_ppl","train_tok_per_s")},
            "history":summary["history"],"seal":seal,"adapter":adapter,
            "recursion":{k:v for k,v in rec.items() if k!="row"},
            "web3node_all":web3node_all_check(),
            "stock":stock_adapter([0.02,-0.01,0.03,0.005,-0.02,0.04,0.01,-0.005]),
            "chain_valid":verify_chain(chain),"chain_tip":chain[-1]["close"]}

def web3node_all_check(root=None):
    """Compile ALL web3node modules; count selftest/receipt surfaces."""
    root=Path(root or Path(__file__).resolve().parents[3]/"web3node")
    files=sorted(root.rglob("*.py")); bad=[]; selftest=0; receipts=0
    for f in files:
        try: compile(f.read_bytes(),str(f),"exec")  # hermetic: no .pyc write (RO sandbox)
        except Exception: bad.append(str(f.relative_to(root)))
        t=f.read_text(errors="ignore")
        if "def selftest" in t or "_gaia_selftest" in t: selftest+=1
        if "gaia_receipt" in t or "canonical_close" in t: receipts+=1
    return {"modules":len(files),"compile_ok":len(files)-len(bad),"compile_fail":bad[:10],
            "selftest_surfaces":selftest,"receipt_surfaces":receipts}

def stock_adapter(returns,ticker="TEST",price=100.0):
    """JuniorStock math inference: returns -> trit signal -> paper gate.
    Paper-only, cap 25000c, kill switch via local_paper.evaluate."""
    import importlib.util, statistics
    vals=[float(x) for x in returns]; scale=statistics.mean(abs(x) for x in vals) or 1e-9
    trits=[1 if x>0.5*scale else -1 if x<-0.5*scale else 0 for x in vals]
    score=sum(trits)/max(1,len(trits)); side="buy" if score>0 else "sell" if score<0 else "hold"
    notional_c=min(25000,int(abs(score)*25000)); qty=round((notional_c/100)/price,6) if price else 0
    gate=None
    p=Path(__file__).resolve().parents[3].parent/"JuniorStock/src/juniorstock/gate/local_paper.py"
    if p.exists() and side!="hold":
        spec=importlib.util.spec_from_file_location("local_paper",p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        gate=m.evaluate(ticker,side,qty,price)
        killed=m.evaluate(ticker,side,qty,price,kill_switch=True)
    else: killed={"pass":False,"reason":"kill_switch_active","paper_only":True,"broker":False,"standalone_fallback":True}
    return {"trits":trits,"score":round(score,4),"side":side,"notional_c":notional_c,
            "cap_c":25000,"paper_only":True,"broker":False,"gate":gate,"kill_switch_test":killed,
            "adapter":web3node_adapter(trits[:8])}

if __name__=="__main__":
    import sys
    import os; base=Path(os.environ.get("JUNIORCLOUD_ROOT", str(Path(__file__).resolve().parents[4])))
    out=base/"bench/juniorllm_smoke"
    r=run(base/"bench/corpus/manifest.json",base/"bench/corpus/corpus.jsonl",out,
          steps=int(sys.argv[1]) if len(sys.argv)>1 else 12)
    print(json.dumps(r,indent=1))

# --- scaling flip (additive): 6M/4B/12B/24B+ ternary, model-agnostic ---
# Config table mirrors goldend/goldend/scaling.py CONFIGS (parity-tested);
# JuniorHome stays standalone, no goldend import. 32KB = tile working set.
SCALE_CONFIGS={
 "6M":{"vocab":4096,"dim":192,"layers":12,"heads":6,"kv_heads":2,"ffn":640},
 "4B":{"vocab":32768,"dim":3072,"layers":32,"heads":24,"kv_heads":8,"ffn":8192},
 "12B":{"vocab":32768,"dim":5120,"layers":44,"heads":40,"kv_heads":8,"ffn":13824},
 "24B+":{"vocab":32768,"dim":6656,"layers":52,"heads":52,"kv_heads":8,"ffn":17920}}
def flip_scale(label="4B",generator=None,prev="0"*16,bandwidth_gbs=120.0):
    """Inject scale config into inference; any local generator proposes
    4 trits (scale,tile,sort,chain), chain +1 rejected-not-repaired.
    Ceilings are bounds: BW full-model-read/token, ops 1/ternary-param."""
    if label not in SCALE_CONFIGS: raise ValueError(f"unknown scale {label!r}")
    c=SCALE_CONFIGS[label]; d,nl=c["dim"],c["layers"]
    kv_dim=c["kv_heads"]*(d//c["heads"]); emb=c["vocab"]*d
    per_layer=2*d*d+2*kv_dim*d+3*c["ffn"]*d; tern=nl*per_layer
    total=emb+tern+(2*nl+1)*d; model_b=tern*0.28125+(emb+(2*nl+1)*d)*2
    kv32=2*nl*kv_dim*32768*1.0625
    accepted,trits=True,[1,1,1,-1]
    if generator is not None:
        if not callable(generator): raise ValueError("generator must be a local callable")
        vals=list(generator({"protocol":PROTOCOL,"scale":label,"config":dict(c)}))[:4]
        trits=[1 if float(x)>0.33 else -1 if float(x)<-0.33 else 0 for x in vals]
        trits+=[0]*(4-len(trits)); accepted=trits[3]!=1
    pack="".join(f"{sum({0:0,1:1,-1:2}[t]<<(2*i) for i,t in enumerate(trits[j:j+4])):02x}"
                 for j in range(0,4,4))  # gaia LSB I2_S
    note=(f"flip_scale {label} params={total} model_gib={model_b/2**30:.4f} "
          f"resid32_gib={(model_b+kv32)/2**30+0.5:.4f} accepted={accepted}")
    return {"accepted":accepted,"label":label,"config":dict(c),"total_params":total,
            "ternary_params":tern,"model_tq2_gib":round(model_b/2**30,4),
            "residency_32k_gib":round((model_b+kv32)/2**30+0.5,4),
            "bw_ceiling_tok_s":round(bandwidth_gbs*1e9/model_b,2),
            "gops_for_10_tok_s":round(tern*10/1e9,2),
            "tile_rows_32kb":int((32768-d)//(d//4)),"trits":trits,
            "adapter":web3node_adapter(trits),"receipt":receipt(note,prev,pack)}
