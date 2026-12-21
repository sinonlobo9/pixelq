.PHONY: install test lint smoke train train-v1 eval random report-v1

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

smoke:
	python -m pixelq.train --config configs/smoke.yaml

train:
	python -m pixelq.train --config configs/rainbow_lite.yaml

train-v1:
	python -m pixelq.train --config configs/v1_dqn_equivalent.yaml

eval:
	python -m pixelq.evaluate runs/rainbow_lite/best.pt --episodes 30 --video results/demo.mp4

random:
	python -m pixelq.evaluate --random --episodes 30

report-v1:
	python -m pixelq.report_v1
