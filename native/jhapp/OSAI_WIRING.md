# JuniorOSai / JuniorLLM screens: wiring

Protocol: goldend-osai-omega/1

## main.py: no change needed

native/jhapp/main.py already loads both new screen modules:

    OPTIONAL_SCREEN_MODULES = ("osai_screen", "llm_screen")

load_optional_screens() imports each module and calls its register(app), which returns
[(sid, title, screen)]. New screens are placed before Settings. A missing or broken module
is logged and skipped, so the window still opens.

New files (additive, no existing native file edited):

- native/jhapp/osai_screen.py: "JuniorOSai" (id "osai"): engine self-check, system status,
  model slot (load check, tokens/s), vault / Obsidian / ledger table, JuniorOmega stub errors.
- native/jhapp/llm_screen.py: "JuniorLLM session" (id "llm"): model slot state, templates,
  fill-in, preview, guardrail check, send, local history with clear.

## Existing "prompt" and "inference" screens

The new screens sit beside "JuniorLLM Prompt" (prompt) and "Inference" (inference); nothing
replaces them. Whether to remove or rename the old two is the native owner's choice.

## Packaging (.deb)

- build-deb.sh already copies all of native/jhapp and ports/osai, so the new files and STATUS.md
  are included. It deletes tests/.
- Sibling repos JuniorLLM (kernels, guardrails, vault) and JuniorHome itself (web3node gate,
  ledgers) are needed for full status; without them the modules return real "missing" errors.
- python3-numpy is recommended (engine kernels); python3-gi and GTK 4 are required.
- A C compiler (cc/gcc) is optional: without it the engine self-check still runs the Python
  kernels and reports the C build error.
- Not bundled and not downloaded: a llama.cpp runtime and an in-house model GGUF. Without them
  the slot says "no model yet" and Send answers "no model yet"; no canned text is shown.

## Tested

Xvfb :78, JH_NATIVE_PROFILE=osaitest, screenshots kept locally, not in the repo.
