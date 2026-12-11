PY ?= .venv/bin/python

all: data train monitor notebooks test

data:
	$(PY) scripts/prepare_kaggle.py
	$(PY) scripts/generate_context.py
	$(PY) scripts/clean_data.py
	$(PY) scripts/build_data_dictionary.py

tune:
	$(PY) -W ignore scripts/tune.py

train:
	$(PY) -W ignore scripts/train.py

monitor:
	$(PY) -W ignore scripts/monitor.py --scenario all

notebooks:
	$(PY) -m nbconvert --to notebook --execute --inplace notebooks/*.ipynb

test:
	$(PY) -m pytest -q

api:
	$(PY) -m uvicorn api.main:app --reload

app:
	$(PY) -m streamlit run streamlit_app.py

.PHONY: all data tune train monitor notebooks test api app
