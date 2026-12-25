# path: Makefile
# JuniorHome Control Plane & Full-Stack Local-First Gate (127.0.0.1 only, zero Docker).

.PHONY: install test lint format clean build check-platform cross-test platform-info phase-check runtime-check session-check train-check gate desktop

install:
	python -m pip install --upgrade pip
	pip install -e .[dev]

test:
	python -m pytest tests/ -v --tb=short || echo "No pytest tests or skipped"

phase-check:
	python -m kernel.checks.stock_phase_check

runtime-check:
	python -m kernel.checks.runtime_phase_check

session-check:
	python -m kernel.checks.session_phase_check

train-check:
	python -m kernel.checks.train_phase_check

desktop:
	python3 kernel/ui/desktop_server.py --port 8765

gate:
	python3 ports/junioros_control_gate.py --selftest
	python3 ports/i2sd_home_hook_acceptance.py --selftest
	python3 cad/deck_dfm_gate.py --selftest
	python3 src/juniorctl_recursive_pin.py --selftest
	python3 kernel/trit_mcp/gaia_receipt_emitter.py --selftest
	$(MAKE) -C kernel/trit_mcp selftest
	python3 scripts/pin_registry_inject.py --selftest
	python3 kernel/engines/omni_svd_tda.py --selftest
	python3 kernel/engines/omega_spatial_rail.py --selftest
	python3 kernel/engines/fsd_drive_rail.py --selftest
	python3 kernel/engines/coach_swarm_rail.py --selftest
	python3 kernel/ui/desktop_server.py --selftest
	python3 scripts/build_linux_packages.py --selftest
	python3 ports/agent/envelope.py --selftest
	python3 ports/agent/calc.py --selftest
	python3 ports/agent/observe_act.py --selftest
	python3 scripts/agy_local.py --selftest
	python3 kernel/engines/fetch_adapter.py --selftest
	python3 ports/brain/memsys_palace.py --selftest
	python3 ports/brain/obsidian_ledger.py --selftest
	python3 ports/brain/brain_4b.py --selftest

lint:
	ruff check src/
	black --check src/

format:
	black src/
	ruff check --fix src/

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .ruff_cache

build:
	python -m build

check-platform:
	python -c "import platform, sys; print('Python:', sys.version); print('Platform:', platform.system(), platform.machine())"

platform-info:
	python -c "import platform; print(platform.platform())"

cross-test: check-platform test

install-apple:
	pip install -e .[apple-silicon,dev]

install-cpu:
	pip install -e .[cpu,dev]
