# MISSING_PIPES120 — pipe audit + UI purity enforcement stage
Pipe audit (JuniorHome clone pin_registry 28 slots vs live
endpoint census 50 routes vs mcp.toml vs goldend surfaces):
8 gaps — variant_pipes.toml declared-but-absent; per-module
/api/<slug>/status 0/28 live (pair Refresh unbacked, fallback
now labelled in UI); mcp interface declared 3/28 while GEP
pipes 5 undeclared modules; binding collisions omni_svd_tda
(slots 2+5), catalogue.py (8,18,19,21,22), envelope_parity
(26,27,28); companion_overlay JuniorLLM declared/absent;
mcp.toml six unslotted toggles. Non-gaps: JuniorCloud
profile + JuniorSolana archive carry no binding by design.
Codified goldend missing_pipes120 (ecosystem 118, suite
512/512).
UI enforcement: modern pair Links tab now renders the
non-synthetic data guidelines as an enforcement panel
(purity_gate120 rules + measured states) and the missing
pipes list, alongside the MCE/bases/ports admin. Desktop
integration bench re-run all_pass.
