.PHONY: demo export f02 f02-export f03 f03-export f04 f04-export f05 f05-export f06 f06-export f07 f07-export f08 f08-export f09 f09-export f10 f10-export test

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

f05:
	python3 scripts/run_f05.py

f05-export:
	python3 scripts/run_f05.py --headless

f06:
	python3 scripts/run_f06.py

f06-export:
	python3 scripts/run_f06.py --headless

f07:
	python3 scripts/run_f07.py

f07-export:
	python3 scripts/run_f07.py --headless

f08:
	python3 scripts/run_f08.py

f08-export:
	python3 scripts/run_f08.py --headless

f09:
	python3 scripts/run_f09.py

f09-export:
	python3 scripts/run_f09.py --headless

f10:
	python3 scripts/run_f10.py

f10-export:
	python3 scripts/run_f10.py --headless

test:
	PYTHONPATH=src python3 -m pytest
