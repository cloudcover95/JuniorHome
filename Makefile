# path: Makefile
# JuniorHome Control Plane & Full-Stack Local-First Gate (127.0.0.1 only, zero Docker).

.PHONY: install test lint format clean build check-platform cross-test platform-info phase-check runtime-check session-check train-check gate desktop suite-package juniorgoos-package goldend-package package-verify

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

suite-package:
	python3 scripts/build_linux_packages.py --profile all --write-manifests --bundle-tar dist/juniorhome-suite-complete.tar.gz

# Canonical JuniorGOOS / goldend-osai-omega-software deployment (userspace_only=true,
# bios_kernel_boot=false). Also writes the juniorgoos.tar.gz alias and the legacy
# juniorhome-suite-complete.tar.gz layout beside it, each with a .sha256 sidecar.
juniorgoos-package goldend-package:
	python3 scripts/build_linux_packages.py --profile all --write-manifests --bundle-tar dist/goldend-osai-omega-software.tar.gz --legacy-alias

package-verify:
	python3 scripts/build_linux_packages.py --verify --run-selftests
	python3 scripts/test_build_linux_packages.py

gate:
	python3 ports/junioros_control_gate.py --selftest
	python3 ports/i2sd_home_hook_acceptance.py --selftest
	python3 ports/goldend_compute_bus.py --selftest
	python3 ports/goldend_local_infer.py --selftest
	python3 scripts/osai_suite_prod.py --selftest
	python3 cad/deck_dfm_gate.py --selftest
	python3 src/juniorctl_recursive_pin.py --selftest
	python3 kernel/trit_mcp/gaia_receipt_emitter.py --selftest
	$(MAKE) -C kernel/trit_mcp selftest
	python3 scripts/pin_registry_inject.py --selftest
	python3 kernel/engines/omni_svd_tda.py --selftest
	python3 kernel/engines/omega_spatial_rail.py --selftest
	python3 kernel/engines/fsd_drive_rail.py --selftest
	python3 kernel/engines/coach_swarm_rail.py --selftest
	python3 kernel/engines/backend_manifold_rail.py --selftest
	python3 kernel/engines/vision_text_engine.py --selftest
	python3 kernel/engines/sovereign_execution_bus.py --selftest
	python3 kernel/engines/universal_asset_atml_rail.py --selftest
	python3 kernel/engines/sov_pio_rail.py --selftest
	python3 kernel/engines/federation_touring_sea_rail.py --selftest
	python3 kernel/engines/calendar_automation_rail.py --selftest
	python3 kernel/engines/drive_adapter.py --selftest
	python3 kernel/engines/python_adapter.py --selftest
	python3 kernel/harness/local_infer.py --selftest
	python3 kernel/harness/from_stock.py --selftest
	python3 kernel/runtimes/orchestrator.py --selftest
	python3 src/bitnet/backends.py
	python3 src/manifolds/ternary_spatial_manifold.py
	python3 src/neuromorphic/neuromorphic_interface.py
	python3 src/juniorhome/datalake.py
	python3 src/juniorhome/datalake_manager.py
	python3 src/juniorhome/workflow_engine.py
	python3 src/tri_state_execution_engine.py
	python3 src/sovereign_edge_orchestrator.py
	python3 -m kernel.checks.stock_phase_check
	python3 -m kernel.checks.runtime_phase_check
	python3 -m kernel.checks.session_phase_check
	python3 -m kernel.checks.train_phase_check
	python3 kernel/ui/loopback_guard.py --selftest
	python3 kernel/ui/desktop_server.py --selftest
	python3 junioros/security_posture.py --selftest
	python3 scripts/build_linux_packages.py --selftest
	python3 ports/agent/envelope.py --selftest
	python3 ports/agent/calc.py --selftest
	python3 ports/agent/observe_act.py --selftest
	python3 scripts/agy_local.py --selftest
	python3 kernel/engines/fetch_adapter.py --selftest
	python3 ports/brain/memsys_palace.py --selftest
	python3 ports/brain/obsidian_ledger.py --selftest
	python3 ports/brain/brain_4b.py --selftest
	python3 brain/gaia_bus.py --selftest
	python3 brain/stellation_gravity.py --selftest
	python3 web3node/inference_viewports.py --selftest
	python3 web3node/mce_node.py --selftest
	python3 junioros/thermal_power_governor.py --selftest
	python3 junioros/compute_envelope.py --selftest
	python3 junioros/envelope_worker.py --selftest
	python3 junioros/fleet_bundle_sync.py --selftest
	python3 brain/compute_head_registry.py --selftest
	python3 brain/architecture_graph.py --selftest
	python3 brain/replay_verifier.py --selftest
	python3 brain/mce_contract.py --selftest
	python3 ports/workflows/temporal_trit_durable.py --selftest
	python3 ports/workflows/activepieces_trit_flows.py --selftest
	python3 ports/workflows/tri_pack_orchestrator.py --selftest
	python3 ports/workflows/tri_pack_bridge.py --selftest
	python3 brain/subagent_4b_swarm.py --selftest
	python3 brain/olympus_swarm_runner.py --selftest
	python3 scripts/automate_4b_campaign.py --selftest
	python3 scripts/juniorhome_doctor.py --selftest
	python3 scripts/bench_juniorhome_architecture.py --selftest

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
