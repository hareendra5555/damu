.PHONY: install lint typecheck test test-fast serve docker demo check

install:
	pip install -e ".[live,service,dev]"

lint:
	ruff check damu tests

typecheck:
	mypy damu

test-fast:
	pytest -q -m "not slow"

test:
	pytest -q --cov=damu --cov-report=term

check: lint typecheck test

serve:
	DAMU_AUTH_DISABLED=true damu serve --port 8000

demo:
	damu phantom --case lung --out data/lung
	damu run --mode offline --diag-ct data/lung/diag_ct --report data/lung/report.pdf \
	         --planning-ct data/lung/planning_ct --out out/lung
	damu evaluate --rtstruct out/lung/RTSTRUCT_DAMU_DRAFT.dcm --planning-ct data/lung/planning_ct \
	              --reference data/lung/ground_truth/gtv_planning.nii.gz

docker:
	docker build -t damu .
