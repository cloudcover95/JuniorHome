# ports/osai in-house module

Protocol: goldend-osai-omega/1. Python and C only, 127.0.0.1 only, no model download.

Files: engine.py, slot.py, system.py, session.py, vault.py, tests/test_inhouse.py, STATUS.md.
Screens: native/jhapp/osai_screen.py, native/jhapp/llm_screen.py. config.py gains one helper,
repo_or_missing; no existing line is changed.

Tests on a clean copy of branch native-scene-jhcore, Dec 23 2026:
- With sibling repos: 36 passed, 1 expected failure (ph_apps needs web3node/vr_opt.py, not in this repo).
- Without sibling repos: 22 passed, 14 skipped (sibling repo missing), the same expected failure.

Known open problem on this branch: prompts.send (the older Prompt screen) does not refuse to send
when the JuniorLLM repo, and so its guardrails, are missing. session.send does refuse.

Not present: in-house trained weights, a tokenizer, a local text runtime. With no model, the slot
and Send report "no model yet" and show no answer text.
