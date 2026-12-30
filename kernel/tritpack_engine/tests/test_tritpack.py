# SPDX-License-Identifier: MIT
import random, subprocess, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tritpack import *

class TestCanonical(unittest.TestCase):
    def test_gaia_ms_vectors(self):
        self.assertEqual(pack_i2s([0,1,-1,0],"gaia").hex(),"24")
        self.assertEqual(pack_i2s([0,1,-1,0],"ms").hex(),"49")
        self.assertEqual(pack_i2s([0,1,-1,0,1,1,-1],"gaia").hex(),"2425")
        self.assertEqual(pack_i2s([0,1,-1,0,1,1,-1],"ms").hex(),"494a")
        self.assertEqual(pack_i2s([0,0,0,0],"ms").hex(),"55")
    def test_roundtrips_all_formats(self):
        rng=random.Random(0)
        for n in (0,1,4,5,7,64,65,1000):
            for z in (0.0,0.25,0.5,0.9,1.0):
                trits=[0 if rng.random()<z else rng.choice((-1,1)) for _ in range(n)]
                for fmt in FORMATS:
                    p=pack(trits,fmt)
                    self.assertEqual(unpack(p["data"],n,fmt,p["nnz"]),trits,(n,z,fmt))
    def test_reject_not_repair(self):
        for bad in ([2],[-2],[True],[0.5]):
            with self.assertRaises(ValueError): pack(bad)
        with self.assertRaises(ValueError): unpack_base243(bytes([243]),5)
        with self.assertRaises(ValueError): unpack_i2s(bytes([0xFF]),4,"gaia")
        with self.assertRaises(ValueError): junior_absmean([float("nan")])
        with self.assertRaises(ValueError): unpack_bitcos(b"\xff",64)
    def test_layout_router(self):
        self.assertEqual(choose_format(0.30)["format"],"base243")
        self.assertEqual(choose_format(0.50)["format"],"bitcos")
        self.assertEqual(choose_format(0.39)["format"],"base243")
        self.assertEqual(choose_format(0.39,prev="bitcos")["format"],"bitcos")
        self.assertEqual(choose_format(0.90)["format"],"csr_ternary")
        self.assertEqual(choose_format(0.90,use_case="hot")["format"],"i2s_gaia")
    def test_junior_absmean(self):
        q=junior_absmean([10.0,-10.0,0.1,-0.1])
        self.assertEqual(q["trits"],[1,-1,0,0]); self.assertEqual(q["energy"],2)
        self.assertEqual(junior_absmean([])["trits"],[])
        self.assertEqual(junior_absmean([0.0]*8)["trits"],[0]*8)
    def test_scorer_identities(self):
        rng=random.Random(1)
        for _ in range(200):
            a=[rng.choice((-1,0,1)) for _ in range(64)]
            b=[rng.choice((-1,0,1)) for _ in range(64)]
            dot,ham=dot_ham(a,b)
            self.assertEqual(dot,sum(x*y for x,y in zip(a,b)))
            self.assertEqual(ham,sum(abs(x-y) for x,y in zip(a,b)))  # ham=L1 positions
            ap,an,ea=planes(a); bp,bn,eb=planes(b)
            self.assertEqual(route_key_planes(ap,an,bp,bn,ea,eb),11*dot-9*ham)
            self.assertGreaterEqual(key_upper_bound(ea,eb),11*dot-9*ham)
        self.assertTrue(score([1]*64,[1]*64)["pass"])
    def test_container(self):
        trits=[1,0,-1,1,0,0,-1]*10
        blob,header=compile_container(trits,"auto")
        h2,t2=parse_container(blob)
        self.assertEqual(t2,trits); self.assertTrue(verify_container(blob)["ok"])
        bad=bytearray(blob); bad[-40]^=1
        with self.assertRaises(ValueError): parse_container(bytes(bad))
    def test_scan_prune_exact(self):
        rng=random.Random(2)
        rows=[[rng.choice((-1,0,1)) for _ in range(64)] for _ in range(500)]
        s=scan(rows[0],rows,gate=0)
        brute=sorted(({"idx":i,"key":score(rows[0],r,0)["key"]} for i,r in enumerate(rows)
                      if score(rows[0],r,0)["key"]>=0),key=lambda x:-x["key"])
        self.assertEqual(s["hits"],brute)
    def test_cli_end_to_end(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"in.json"; src.write_text("[1,0,-1,1,1,0,-1,0]")
            tpk=Path(d)/"out.tpk"; out=Path(d)/"back.json"
            env={"PYTHONPATH":str(root)}
            import os; env={**os.environ,**env}
            for cmd in (["pack",str(src),"-o",str(tpk)],["verify",str(tpk)],
                        ["unpack",str(tpk),"-o",str(out)],["bench","--n","1000","--rows","50"]):
                r=subprocess.run([sys.executable,"-m","tritpack",*cmd],
                                 capture_output=True,text=True,env=env)
                self.assertEqual(r.returncode,0,(cmd,r.stderr))
            import json
            self.assertEqual(json.loads(out.read_text())["trits"],[1,0,-1,1,1,0,-1,0])

if __name__=="__main__": unittest.main()

class TestV11Gemipacker116(unittest.TestCase):
    def test_strict_padding_and_length(self):
        with self.assertRaises(ValueError): unpack_i2s(bytes([0x40]),3,"gaia")
        with self.assertRaises(ValueError): unpack_i2s(bytes([0x24,0]),4,"gaia")
        with self.assertRaises(ValueError): unpack_base243(pack_base243([1,0,0,0,1]),4)
        with self.assertRaises(ValueError): unpack_bitcos(pack_bitcos([1]+[0]*7)+b"\x00",8)
        # ms padding trit is code 01: [0,0,0] -> 0x15, 0x55 has nonzero pad trit? pad slot code01=0 ok
        self.assertEqual(unpack_i2s(bytes([0x55]),3,"ms"),[0,0,0])
    def test_ham_l1_vs_pos(self):
        s=score([1,-1,0],[-1,1,0])
        self.assertEqual((s["ham_l1"],s["ham_pos"],s["opposite_sign_d"]),(4,2,2))
        self.assertEqual(s["key_pos_legacy"]-s["key"],9*2)
    def test_block_adaptive_mixed_and_auto(self):
        rng=random.Random(3)
        trits=[rng.choice((-1,1)) for _ in range(4096)]+[0 if rng.random()<0.95 else rng.choice((-1,1)) for _ in range(4096)]
        auto=pack(trits,"auto"); self.assertEqual(auto["format"],"block_adaptive")
        self.assertLess(auto["bytes"],pack(trits,"bitcos")["bytes"])
        self.assertEqual(unpack(auto["data"],auto["n"],auto["format"],auto["nnz"]),trits)
        uni=[rng.choice((-1,0,1)) for _ in range(8192)]
        self.assertEqual(pack(uni,"auto")["format"],"base243")  # header not paid when losing
        for n in (0,1,255,256,257,1000):
            t=[rng.choice((-1,0,1)) for _ in range(n)]
            p=pack(t,"block_adaptive")
            self.assertEqual(unpack(p["data"],n,"block_adaptive",p["nnz"]),t)
        with self.assertRaises(ValueError): unpack_block_adaptive(b"\x09\x00\x01\x00",10)
    def test_audit_wire(self):
        from tritpack.audit import wire_self_check, audit_workspace
        self.assertTrue(wire_self_check()["ok"])
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r=audit_workspace(d,expected=("Missing",))
            self.assertFalse(r["ok"])  # missing expected repo fails (RTF v2 passed)

class TestZeroDictRaw(unittest.TestCase):
    def test_scan_raw_parity_and_reuse(self):
        rng=random.Random(7)
        rows=[[0 if rng.random()<0.3153 else rng.choice((-1,1)) for _ in range(64)] for _ in range(500)]
        q=rows[3][:]
        for gate in (-320,-160):
            d=scan(q,rows,gate=gate)
            cnt,pr,oi,ok=scan_raw(q,rows,gate=gate)
            self.assertEqual(sorted((int(oi[i]),int(ok[i])) for i in range(cnt)),
                             sorted((h["idx"],h["key"]) for h in d["hits"]))
            self.assertEqual(pr,d["pruned"])
            cnt2,_,oi2,_=scan_raw(q,rows,gate=gate,out_idx=oi,out_key=ok)
            self.assertIs(oi2,oi); self.assertEqual(cnt2,cnt)
        bi,bk=argmax_raw(q,rows)
        self.assertEqual(bk,max(h["key"] for h in scan(q,rows,gate=-10**9)["hits"]))

class TestDualParity(unittest.TestCase):
    def test_flip_parity_identity_disjoint(self):
        from tritpack import dual_parity_score, tanimoto_gate, energy_window, topk_tanimoto
        rng=random.Random(11)
        for _ in range(200):
            x=[rng.choice((-1,0,1)) for _ in range(64)]
            y=[rng.choice((-1,0,1)) for _ in range(64)]
            s=dual_parity_score(x,y)
            self.assertEqual(dual_parity_score([-t for t in x],[-t for t in y])["j"],s["j"])
            self.assertEqual(dual_parity_score(x,[-t for t in y])["j"],-s["j"])
            self.assertEqual(s["legacy_key"],20*s["dot"]-9*s["union"])
        q=[1]*15+[0]*49; r=[0]*15+[1]*15+[0]*34
        s=dual_parity_score(q,r)
        self.assertEqual((s["j"],s["legacy_key"]),(0.0,-270))  # legacy passes -320, J=0
        self.assertFalse(tanimoto_gate(s["dot"],s["union"],1,4,True))
        rows=[q,r,[-t for t in q]]
        self.assertEqual(topk_tanimoto(q,rows,1,4,True,2)[0],(0,15,15,1))
        self.assertEqual(topk_tanimoto([-t for t in q],rows,1,4,True,2),[(2,15,15,1),(0,15,15,-1)])  # polarity desc
        self.assertEqual(energy_window(40,1,4),(10,64))
        self.assertEqual(energy_window(0,1,4),(1,0))
    def test_scan_raw_window_fn0(self):
        from tritpack import scan_tanimoto_raw, topk_tanimoto
        rng=random.Random(5)
        rows=[[0 if rng.random()<0.7 else rng.choice((-1,1)) for _ in range(64)] for _ in range(400)]
        q=rows[0][:]
        cnt,scanned,oi,on,od,op=scan_tanimoto_raw(q,rows,1,2,True)
        raw=sorted((int(oi[i]),int(on[i]),int(od[i]),int(op[i])) for i in range(cnt))
        self.assertEqual(raw,sorted(topk_tanimoto(q,rows,1,2,True,10**6)))
        self.assertLessEqual(scanned,400)
