# READY TO COMMIT: native app, jhcore, scene ports module

Protocol: goldend-osai-omega/1. Nothing has been committed or pushed.

## Test results (run from the JuniorHome root)

    python3 -m unittest discover -s ports/scene/tests -t .    -> 18 tests, OK
    python3 -m unittest discover -s native/tests -t .         -> 35 tests, OK (29 jhcore + 6 rules)

ports/osai tests need pytest, which is not installed here, so they were not run.

## Files ready to commit

ports/scene/
- __init__.py
- data.py  (fix: stage_colors imported the removed ports.scene.ffdata, so drawing a match crashed; now imports from .data)
- fight.py  (fix: DI was re-applied to the current velocity every hitstun frame, so a held stick cancelled knockback; DI is now measured from the launch angle of the hit, capped at 18 degrees)
- kernel.json
- tests/__init__.py
- tests/test_scene.py

native/jhcore/
- __init__.py, paths.py, settings.py, logs.py, supervisor.py, repomod.py
- gate.py, osaibridge.py (imports ports.osai only; no core/ fallback), inference.py
- climbs.py, modules.py, modules_local.py

native/jhapp/
- __init__.py, __main__.py, widgets.py, scene_screen.py, builder_screen.py
- screens.py  (fix: Avatar falls back to the local Cub mesh when ports.osai omega.cub_mesh returns an empty vertex list)
- main.py  (loads optional osai_screen.py / llm_screen.py safely; missing or broken files are logged and the window still opens)
- osai_screen.py and llm_screen.py belong to the other worker; they load through register(app) and opened in the smoke test. Not edited here.

native/tests/
- __init__.py, test_jhcore.py, test_rules.py

native/packaging/
- build-deb.sh  (links resources/repos/FrameForge and FrameForge2D so ports/osai finds them when installed)
- juniorhome, juniorhome.desktop, juniorhome.svg, uninstall.sh, changelog, copyright
- deb/juniorhome_0.3.0_amd64.deb  (build output, 1,522,924 bytes; do not commit unless builds are committed)

native/READY_TO_COMMIT.md (this file)

Do not commit: native/venv/ (old PySide6 environment, unused), any __pycache__/.

## Known failures and gaps

- The installed /opt/juniorhome is the earlier 0.3.0 build. The rebuilt .deb above contains the fixes but was not installed or re-tested (uninstall/reinstall not redone).
- The installed build before the packaging fix could not install modules: ports/osai guardrails reported the FrameForge schema validator missing, because FrameForge was bundled as resources/frameforge, not resources/repos/FrameForge. Fixed in build-deb.sh, not verified from an installed package.
- The shipped FrameForge CPU policy is absent (policy.ffbn.json present=false, no weights file). The CPU uses the FrameForge2D default 8x16 ternary intent policy.
- CPU recovery is strong: a smash KOs the CPU from about 120% near the edge and about 180% from centre. Scripted bot matches mostly end on time.
- JuniorStock LICENSE is malformed/unclear for distribution (see packaging/copyright).
- native/jhapp/OSAI_WIRING.md has not appeared. Wiring is outstanding only if that file asks for something beyond the optional loader already in main.py.
- Climbs SQLite connections are not closed explicitly (ResourceWarning in tests); no data loss seen.
- Screenshots of every screen are incomplete: /workspace/juniorhome-run/screens/native has home, scene, builder, stonefield and avatar only.
- No fake-Ollama test of the AI module path was written yet.
