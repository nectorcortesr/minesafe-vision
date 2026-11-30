.PHONY: demo export test

demo:
	python3 scripts/run_demo.py

export:
	python3 scripts/run_demo.py --headless --missing-frame 25

test:
	PYTHONPATH=src python3 -m pytest
