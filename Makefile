.PHONY: install test inspect persistence ridge lightgbm verify clean-generated

# Trusted project root for `make verify` -- the checkout whose configs/data.yaml
# is treated as the canonical, trusted policy (GATE-001 correction round 3).
# Override only to audit against a different trusted checkout, never against
# the run directory being audited.
PROJECT_ROOT ?= .

install:
	python -m pip install -r requirements.txt
	python -m pip install -e .

test:
	pytest -q

inspect:
	PYTHONPATH=src python scripts/inspect_data.py --config configs/data.yaml --output docs/data_contract.md

persistence:
	python scripts/run_experiment.py --config configs/000_persistence.yaml

ridge:
	python scripts/run_experiment.py --config configs/010_ridge_residual.yaml

lightgbm:
	python scripts/run_experiment.py --config configs/020_lgbm_residual.yaml

verify:
	@test -n "$(RUN)" || (echo "Usage: make verify RUN=artifacts/runs/<run-id>" && exit 2)
	PYTHONPATH=src python scripts/verify_run.py --run-dir "$(RUN)" --project-root "$(PROJECT_ROOT)"

# Generated files are intentionally not removed automatically. Delete a
# specific validated run only after recording the decision in DECISIONS.md.
clean-generated:
	@echo "Refusing broad cleanup; remove an explicit artifact path after review."
