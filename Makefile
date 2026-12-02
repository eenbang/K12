PYTHON = python

.PHONY: setup eval test
setup:
	$(PYTHON) -m pip install -r requirements.txt
eval:
	$(PYTHON) -m src.evaluate
test:
	$(PYTHON) -m ruff check predict.py src baseline tests
	$(PYTHON) -m coverage run --source=src,baseline,predict -m unittest discover -s tests
	$(PYTHON) -m coverage report --show-missing --fail-under=80
