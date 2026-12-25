# JuniorLLM + JuniorOSai + goldend in JuniorHome: status

Protocol: goldend-osai-omega/1. Checked Dec 23, 2026, about 3:18 AM (America/Indianapolis), on this
Linux box: 8 CPU cores, 16 GB RAM, Python 3.13.5, numpy 2.5.5, cc present. No llama.cpp runtime and no
GGUF file exist on this machine. Nothing was downloaded and no training was run.

Goal (user): custom, in-house local inference through JuniorHome, JuniorOSai and the goldend
architecture, starting at about 4B parameters. Not a third-party model (Gemma/Qwen) as the product.

Each line says what happened when the part was run: **works**, **partial**, or **stub / receipt only**.

## JuniorLLM (sibling repo JuniorLLM)

| Part | Path | Result |
|---|---|---|
| I2_S pack/unpack | junior_bitnet/i2s.py | works: round trip of 1003 trits exact |
| I2_S C pack | junior_bitnet/i2s_c.py + rails/linux/i2s_pack.c | works: C output equals Python output; tests/test_i2s_c.py 1 passed |
| BitLinear | junior_bitnet/bitlinear.py | works: matches a plain reference; tests/test_bitlinear.py 3 passed |
| Sidecar | junior_bitnet/sidecar.py | alias only: 2 lines, re-exports edgepack |
| Edge pack | junior_bitnet/edgepack.py | works: packs character codes of a short text; not inference |
| Bit-plane kernel | junior_osai/kernels/bitplane.py | works: relative error 0.0 vs dense; its own bench says viable false (0.887x fp32 at 512x512) |
| Front / stack | junior_osai/kernels/front.py, stack.py | works as modules (python -m); running the files directly fails with "attempted relative import". t2_native falls back to numpy because rails/linux/libjunior_bitplane.so is not built |
| C bit-plane | rails/linux/bitplane.c | works when compiled: matches dense reference (rel err < 1e-6); slower than numpy here because of ctypes call overhead |
| Agent stack | junior_osai/agent_stack.py | wrapper over stack.py (plan/step) |
| Goldens | junior_osai/goldens/*.json (40 files) | contract/expectation files, not executable models; tests/test_osai_goldens.py 1 passed |
| Guardrails | agent/guardrails.py, junior_aie/guard_mw.py, adaptations/fable/safety/classifier.py | works: injection blocked, email redacted, classifier allow/refuse |
| CLI | juniorllm/main.py | broken here: ModuleNotFoundError: No module named 'typer'; it routes text and calls no model |
| bitnet_net | bitnet_net/cli.py, node.py, tx.py | local mint/transfer ledger demo; mint is pinned false, not used. tests/test_bitnet_net.py 2 passed |
| Layer manager | ports/layer_mgr.py | partial: tests/test_layer_mgr.py 1 failed, 3 passed |
| End-user LLM card | ports/enduser_llm.py | broken: tests/test_enduser_llm.py fails, ImportError cannot import name 'log' from ports.second_brain |
| Routers | junior_aie/router.py, juniorllm router | works as routing only; picks a port name, returns no model text |

## Training, fine-tuning, distillation, datasets, tokenizer, evaluation

| Part | Path | Result |
|---|---|---|
| Training note | JuniorLLM docs/TRAIN.md | stub: "Steps 0 on a host with no device. trained false. model_pull false." |
| Tiny trainer | JuniorHome kernel/train/tiny_trainer.py | imports; real small SGD on a 2-layer net then ternarized. Not run (training not approved). Tiny, not a 4B model |
| Mini trainer | JuniorHome kernel/train/mini_trainer.py | imports; same kind of tiny net. Not run |
| Distill local | JuniorHome kernel/train/distill_local.py | imports; converts a local JSON weight list to an I2_S pack. Not distillation of a language model |
| LoRA adapters / trainer | JuniorHome src/training/adapters.py, sovereign_trainer.py | cannot import here: ModuleNotFoundError mlx (Apple only) |
| Data runner | JuniorHome src/juniorllm/training/real_data_runner.py | imports; data runner, not a language-model trainer |
| Flywheel | JuniorLLM junior_aie/flywheel.py | receipt only: lora_receipt returns "queued"; no trainer |
| RLVR | JuniorLLM ports/rlvr.py | imports; reward checks and envelopes, no trainer |
| Dataset miner | JuniorLLM pipelines/dataset_miner.py | cannot import: ModuleNotFoundError pandas (from junior_memsys_suite) |
| Corpus | JuniorLLM junior_aie/corpus.py | works: a few public seed notes for retrieval |
| Eval harness | JuniorLLM junior_aie/evalh.py, evals/contracts.py | works: trajectory/label grading; tests/test_evals_contracts.py 5 passed. Not a model quality eval |
| Long-memory eval | JuniorLLM benchmarks/longmen_eval.py | cannot import: needs pandas, openai, groq (external services) |
| Tokenizer | none | no tokenizer implementation found in JuniorLLM Python code |

## JuniorOSai in JuniorHome

| Part | Path | Result |
|---|---|---|
| Status card | web3node/juniorosai.py | works; writes web3node/vault/juniorosai.json; its own ship gate says "prototype - kernel+card, not a 2B checkpoint", weights_on_disk false |
| Harness | web3node/juniorosai_harness.py | works; reports mode kernel-ternary-1.58, trained_weights_on_disk false (looks for ~/.juniorllm/models/bitnet-b1.58-2B-4T-I2_S.gguf, absent) |
| Gate | web3node/osai_gate.py -> gated_pack.py | works: ok true for the default call |
| Ternary kernel | web3node/ternary_kernel.py, prototype_engine.py | works: 4-value demo kernel, clock numpy |
| Pins | kernel/kinship/defaults.py | works: hard locks hold even if a caller passes model_pull/mint true |
| Local infer | kernel/harness/local_infer.py | receipt only: returns status no_local_envelope and writes a receipt |
| Receipts | kernel/trit_mcp/gaia_receipt_emitter.py | receipt writer only |

## Vault, Obsidian, ledger (JuniorCloud systems)

| Part | Path | Result |
|---|---|---|
| JuniorOSai vault | JuniorLLM junior_osai/vault/ | works, read-only: TEAM_REPORT.md and 275 findings/*.md |
| Obsidian bridge | JuniorLLM obsidian/vault_bridge.py | note and SKILL.md pin writer; not called (writes files) |
| JuniorHome Obsidian folder | JuniorHome obsidian/ | exists, empty (0 notes) |
| Second brain | JuniorHome web3node/second_brain.py | note() returns a status dict; write_note() writes a markdown note (added earlier) |
| Vault mesh | JuniorHome web3node/vault_mesh.py | works: writes ledger rows as notes; 0 rows here |
| Team report / brain digest | web3node/team_report.py, brain_digest.py | digest reads team.jsonl; empty here |
| Gaia mesh ledger | web3node/ledger.py | works: tail() returns [] (no ledger file yet); per-row sha3, not chained |
| Juniors ledger | web3node/juniors_ledger.py | works: walk() {ok true, n 0} |
| Vault ledger verify | web3node/ledger_verify.py | works: {ok true, n 0} (web3node/vault has no ledger) |
| Close ledger | JuniorLLM rails/ledger/close_ledger.py | works: append then verify {ok true} on a temp file; sha256 chain |
| Quant brain vault | kernel/notes/quant_brain_obsidian.py | Obsidian notes + ledger bridge for stock signals |

## JuniorOmega (visualization), real errors

- gRPC call: TypeError: execute_pipeline() got an unexpected keyword argument 'input_path'
- Direct call: AttributeError: 'MPSSpatialSVD' object has no attribute 'decompose_mesh'
- Stubs: JuniorOmega core/mps_compute.py, core/sandbox_customizer.py, fabrication/gcode_generator.py are "class X: pass"; core/tda_inference.py returns fixed values
- src/manifolds/ternary_spatial_manifold.py needs Apple MLX (not available)
- src/junioromega/mesh_generator.py returns vertices=None, faces=None (placeholder)

## In-house inference: what exists and what does not

- Exists: ternary kernels (single matrix-vector products), guardrails, prompt templates, vault/ledger/Obsidian records.
- Does not exist: in-house trained language-model weights, a tokenizer, or a runtime that generates text from an in-house model.
- The ternary kernels are not shown to run a 4B model, and nothing here claims they can.
- ports/osai/slot.py reads a local GGUF header (name, architecture, size, parameter count, quantization, license, sha256) and reports "no model yet" when none is set. A llama.cpp-style runtime could run a GGUF, but none is installed, and no third-party model will be downloaded.

## New backend in ports/osai

- engine.py: engine.self_check() runs the repo kernels on synthetic weights and checks them against plain references.
- system.py: system.status() read-only machine, kernel, C path, layer, gate, pin, model slot and vault status.
- session.py: session.templates/render/check/send/history/clear_history. GGUF slot first, loopback Ollama optional second.
- slot.py: slot.status/read_header/sha256/runtime/load_check/bench.
- vault.py: vault.overview/findings/read_finding, read-only, with chain checks.
- tests/test_inhouse.py: engine, slot, session, system, vault and JuniorOmega checks.
- system.status()["junioromega"] (added later): the real JuniorOmega pipeline errors and stub
  files from omega.pipeline_probe, or "JuniorOmega repo not found" when the sibling is missing.

## Native screens (new files, loaded by main.py OPTIONAL_SCREEN_MODULES)

- native/jhapp/osai_screen.py: JuniorOSai status, engine self-check, model slot, vault/ledger view.
- native/jhapp/llm_screen.py: JuniorLLM session: templates, fill-in, guardrails, send, history.
- native/jhapp/OSAI_WIRING.md: wiring (no main.py change needed) and packaging notes.
- Screenshots (Xvfb :78, profile osaitest): local only, not in the repo.

## Tests (Dec 23, about 3:25 AM America/Indianapolis)

- With sibling repos: 36 passed, 1 xfailed (known ph_apps: web3node/vr_opt.py missing).
- Without sibling repos (isolated copy): 22 passed, 14 skipped with the missing-repo reason, 1 xfailed.
- JuniorLLM's own tests, unmodified: test_bitlinear 3, test_i2s_c 1, test_osai_goldens 1,
  test_quant_methods 3, test_backend 2, test_evals_contracts 5, test_ondisk 2, test_junior_aie 9 passed;
  test_enduser_llm 1 failed (cannot import name 'log' from ports.second_brain);
  test_layer_mgr 1 failed, 3 passed.
