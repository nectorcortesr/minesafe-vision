.PHONY: demo export f02 f02-export test

demo:
	python3 scripts/run_demo.py

export:
	python3 scripts/run_demo.py --headless --missing-frame 25

f02:
	python3 scripts/run_f02.py

f02-export:
	python3 scripts/run_f02.py --headless

test:
	PYTHONPATH=src python3 -m pytest
