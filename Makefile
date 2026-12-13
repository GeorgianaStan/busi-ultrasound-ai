# Comenzi rapide (uv). Pe Windows fără `make`, folosiți comenzile din README.
PY ?= uv run python

.PHONY: help setup data eda train evaluate pipeline serve test test-e2e lint slides screenshot docker clean

help:            ## Afișează comenzile disponibile
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:           ## Instalează dependențele (uv sync) + browserul pentru teste UI
	uv sync
	$(PY) -m playwright install chromium

data:            ## Descarcă și pregătește setul BUSI (curățare + split)
	$(PY) -m busi.pipeline data

eda:             ## Generează graficele EDA în reports/figures
	$(PY) -m busi.pipeline eda

train:           ## Antrenează cele 3 modele
	$(PY) -m busi.pipeline train

evaluate:        ## Evaluează, compară și alege modelul final
	$(PY) -m busi.pipeline evaluate

pipeline:        ## Tot fluxul ML: date -> EDA -> antrenare -> evaluare
	$(PY) -m busi.pipeline all

serve:           ## Pornește API + interfața web pe http://localhost:8000
	$(PY) -m uvicorn busi.api.main:app --reload --port 8000

test:            ## Teste unitare + API + pipeline (pytest, cu raport de acoperire)
	$(PY) -m pytest --cov --cov-report=term-missing

test-e2e:        ## Teste UI Playwright (serverul trebuie să ruleze: make serve)
	$(PY) -m pytest -m e2e tests/e2e --base-url http://localhost:8000 -o addopts=""

lint:            ## Verificare stil cod (ruff)
	uv run ruff check src tests scripts

slides:          ## Generează prezentarea PowerPoint cu rezultatele reale (necesită Node.js)
	cd presentation && npm install --no-audit --no-fund && node build_presentation.js

screenshot:      ## Captură a interfeței în docs/ui.png (serverul trebuie să ruleze)
	$(PY) scripts/capture_ui.py

docker:          ## Pornește aplicația în Docker
	docker compose up --build

clean:           ## Șterge rezultatele generate (păstrează datele descărcate)
	rm -rf artifacts reports data/index.csv data/cleaning_report.json data/predictions.db
