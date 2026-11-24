.PHONY: install lint type test check minimum-versions reproduce-synthetic reproduce report docker

install:
	pip install -e ".[dev]"

lint:
	ruff check src tests
	ruff format --check src tests

type:
	mypy

test:
	pytest -m "not network" --cov=loadcast --cov-report=term-missing

check: lint type test

# Test the oldest supported library versions (needs: pip install uv)
minimum-versions:
	uv venv .venv-min --python 3.11
	uv pip install --python .venv-min/bin/python --resolution lowest-direct '.[dev]'
	.venv-min/bin/python -m pytest -m 'not network'

# Offline: the whole pipeline on simulated buildings (what CI runs)
reproduce-synthetic:
	loadcast run --source synthetic --n-synthetic 3 --out out/results.json
	loadcast report --results out/results.json --out out/RESULTS.md --figures out/figures

# Real data (about 120 MB download, checksum-verified; ~15 min on one core)
reproduce:
	loadcast fetch
	loadcast run --source bdg1 --max-buildings 150 --seed 0 --out results/results.json
	loadcast report

report:
	loadcast report

docker:
	docker build -t loadcast .
