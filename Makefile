PY := .venv/bin/python

.PHONY: setup lint typecheck test test-unit test-integration test-all coverage ci demo eval audit audit-replay interview-replay capacity bench all clean

setup:            ## create a local virtualenv and install with dev tools (needs network once)
	python3 -m venv .venv
	$(PY) -m pip install -q -e '.[dev,plots]'

lint:             ## ruff: style, imports, likely bugs
	$(PY) -m ruff check .

typecheck:        ## mypy on the package and the scripts
	$(PY) -m mypy adaptive_interview evaluate.py audit_judge.py capacity.py bench.py

test:             ## fast suite: unit, property, contract, architecture, integration (offline, ~2 s)
	$(PY) -m pytest -q -m "not slow"

test-unit:        ## unit + property tests only
	$(PY) -m pytest -q -m "unit or property"

test-integration: ## integration tests: pipelines, CLI, judge cache replay
	$(PY) -m pytest -q -m integration

test-all:         ## everything, including the statistical checks of the published numbers (~10 s)
	$(PY) -m pytest -q

coverage:         ## all tests with branch coverage; fails under 90%
	$(PY) -m pytest -q --cov --cov-report=term-missing --cov-fail-under=90

ci: lint typecheck coverage  ## what the GitHub Actions workflow runs

demo:             ## scripted demo: real bank questions, simulated answers, 500-seed distribution (offline)
	$(PY) -m adaptive_interview demo --persona inflated_cv --json results/example_record_inflated_cv.json

eval:             ## simulation study -> results/table.md, numbers.md, figures (offline, ~20 s)
	$(PY) evaluate.py

audit:            ## judge audit with a local LLM (needs Ollama + qwen2.5:7b, ~4 min)
	$(PY) audit_judge.py

audit-replay:     ## same audit from the committed cache (offline, no Ollama)
	$(PY) audit_judge.py --replay

interview-replay: ## a full interview with real written answers, judged by the LLM (replayed from cache)
	$(PY) -m adaptive_interview interview --answers data/sample_answers.json --claim 1 --replay --json results/example_record_real_answers.json

capacity:         ## back-of-envelope capacity and cost at Prolific scale -> results/capacity.md (inputs are assumptions)
	$(PY) capacity.py

bench:            ## engine cost per answer and per rebuild from a case record, on this machine (~5 s)
	$(PY) bench.py

all: setup ci demo eval audit-replay interview-replay capacity

clean:
	rm -rf .venv .pytest_cache .mypy_cache .ruff_cache .coverage *.egg-info adaptive_interview/__pycache__ tests/**/__pycache__ tests/__pycache__
