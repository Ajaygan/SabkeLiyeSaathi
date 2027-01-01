.PHONY: install run test ui check eval export seed

install:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

run:
	.venv/bin/python app.py

test:
	.venv/bin/python -m unittest discover -s tests -v

# Requires the app to be running in another terminal (make run)
ui:
	npm install --no-audit --no-fund
	npm run test:ui

check: test
	node --check static/app.js
	node --check static/i18n.js
	.venv/bin/python -m py_compile *.py training/*.py
	.venv/bin/python training/evaluate.py --mode retrieval --isolated

eval:
	.venv/bin/python training/evaluate.py --mode retrieval --isolated

export:
	.venv/bin/python export_training_data.py --out data/exports/training.jsonl --style chat

seed:
	.venv/bin/python seed_from_json.py --reset
