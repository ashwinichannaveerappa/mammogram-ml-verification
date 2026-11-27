# Used by people, Jenkins and GitHub Actions. Run `make help` to list targets.

PYTHON  ?= python3.11
ALLURE  ?= allure
PY      := .venv/bin/python
REPORTS := reports
export PYTHONPATH := src

# $(call suite,name,path): run one test suite and write JUnit, Allure and HTML results.
define suite
	@test -d $(2) || { echo "Suite '$(1)' not implemented yet ($(2) missing)"; exit 3; }
	$(PY) -m pytest $(2) \
		--junitxml=$(REPORTS)/junit/$(1).xml \
		--alluredir=$(REPORTS)/allure-results \
		--html=$(REPORTS)/html/$(1).html --self-contained-html
endef

.PHONY: help setup lint validate-config data split features train \
        test-unit test-data test-performance test-robustness test-regression test-drift \
        test gate baseline traceability report all full clean

help:             ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

setup:            ## create the virtual environment and install pinned packages
	$(PYTHON) -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	$(PY) -m pip check

lint:             ## static checks on code and tests
	$(PY) -m ruff check src tests

validate-config:  ## check configs/config.yaml
	$(PY) -m mammo.config

data:             ## download DMID into data/raw (about 4.7 GB, not in git)
	$(PY) scripts/download_dmid.py

split:            ## fixed train/test split by image, near-duplicates kept together
	$(PY) -m mammo.split

features:         ## build data/processed/features.csv from the images
	$(PY) -m mammo.dataset

train:            ## train and evaluate models, save the best one
	$(PY) -m mammo.train

test-unit:        ## unit verification of each processing step
	$(call suite,unit,tests/unit)
test-data:        ## data integrity checks
	$(call suite,data,tests/data)
test-performance: ## metrics against requirement thresholds
	$(call suite,performance,tests/performance)
test-robustness:  ## metamorphic robustness tests
	$(call suite,robustness,tests/robustness)
test-regression:  ## compare metrics with the stored baseline
	$(call suite,regression,tests/regression)
test-drift:       ## data drift check
	$(call suite,drift,tests/drift)

test:             ## run every test suite that exists
	$(PY) -m pytest tests \
		--junitxml=$(REPORTS)/junit/all.xml \
		--alluredir=$(REPORTS)/allure-results \
		--html=$(REPORTS)/test-report.html --self-contained-html

gate:             ## release quality gate over JUnit results (RELEASE=1 for strict mode)
	$(PY) -m mammo.quality_gate $(REPORTS)/junit $(if $(RELEASE),--release-candidate)

baseline:         ## approve current verified metrics as the regression baseline (review the diff!)
	$(PY) -m mammo.reporting.baseline

traceability:     ## generate traceability matrix, risk table and model card from test results
	$(PY) -m mammo.reporting.traceability

report:           ## build the Allure HTML report (needs the Allure CLI)
	$(ALLURE) generate $(REPORTS)/allure-results -o $(REPORTS)/allure-report --clean

all: train test gate traceability  ## train on the committed feature table, verify, generate evidence

full: data split features all  ## everything from the raw images (downloads 4.7 GB)

clean:
	rm -rf .pytest_cache $(REPORTS)
