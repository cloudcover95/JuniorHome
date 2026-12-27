# JuniorLLM within JuniorOSAI — tech sheet
Goldends local-first directive agent/swarm protocol. `goldend-osai-omega/1` rate 0.05, flags false, loopback 127.0.0.1, no model_pull, MIT adroit equal.
Engine clone of 4B side-training: corpus manifest consume (bench/corpus, 5,222 files ~3.18M tok est) → STE wrapper `ports/train` (BitNet b1.58, vocab512 dim128 L4 smoke; 4B budget 3.322B/TQ2_0 1.032GB scale as throughput allows) → checkpoint sha256 seal → web3node adapter (mce_node/viewports/trit_cache dual I2S gaia internal/MS export) → Goldends receipt chain → contextual recursion depth cap 3 + drift ham stop feeding next corpus capture.
Run: `python3 -m ports.osai.juniorllm.engine 12` from JuniorHome root. Tests: `python3 -m unittest ports.osai.juniorllm.tests.test_juniorllm`.

## Multi-inference stellation bench (bench.py)
10 icosahedron stellation filter identities (family/stride/sign/cut/chiral/depth,
arc_key, gaia I2_S, ham_pq vs base, scorer domain route) x web3node/stock/landsea
signals. TOP3 stell-06/08/09 consensus vs all-10. Tests test_bench.py 5 + engine 7.
Note: stell-09 sign=-1 inverts pack (ham 45 web3node), TOP3 agreement 0.479 there —
consensus is a vote, not coherence proof.

## Swarm training (swarm_train.py)
6 plane shards (os=kernel_engines vault=web3node notes=brain_4b media=http_ui cad=landsea_sim stock=ports_workflows), parallel STE spawn workers, shared init (weight averaging invalid across seeds), TOP3 stellation fold (06+08-0.5*09)/1.5, trit majority consensus, receipt/shard/round + composite, drift-ham stop 0.50, federated rounds redistribute consensus.
Bench 2026-12-26: 1 round 6 steps/shard agg 256 tok/s consensus ppl 221; 3 rounds agg 204 tok/s, consensus ppl 221->132->83.5, agree 0.990, drift 0.0016, composite 6797fc35c25edc08. Single baseline 321 tok/s ppl 22 @36 sequential steps: swarm on 1.5-4 CPU host is slower aggregate and shallower per shard; depth beats breadth at this scale. Value = domain coverage + receipts, not tok/s.
