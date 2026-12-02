.PHONY: demo export f02 f02-export f03 f03-export f04 f04-export test

demo:
	python3 scripts/run_demo.py

export:
	python3 scripts/run_demo.py --headless --missing-frame 25

f02:
	python3 scripts/run_f02.py

f02-export:
	python3 scripts/run_f02.py --headless

f03:
	python3 scripts/run_f03.py

f03-export:
	python3 scripts/run_f03.py --headless

f04:
	python3 scripts/run_f04.py

f04-export:
	python3 scripts/run_f04.py --headless

test:
	PYTHONPATH=src python3 -m pytest
