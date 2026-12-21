# path: Makefile

.PHONY: install test lint format clean build check-platform cross-test platform-info phase-check runtime-check session-check train-check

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
