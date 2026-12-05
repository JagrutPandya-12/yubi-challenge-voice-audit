IMAGE := yubi-voice-audit:1.0.0
PYTHON ?= python3
VENV := .venv
DOCKER_RUN := docker run --rm --user $$(id -u):$$(id -g) -v "$$(pwd)/output:/app/output"

.PHONY: run build test bench demo watch run-local test-local bench-local clean pin-base

## One command: build the image and run the full pipeline end to end.
run: build
	mkdir -p output
	$(DOCKER_RUN) $(IMAGE) run

build:
	docker build -t $(IMAGE) .

## Full automated test suite inside the container.
test: build
	docker run --rm --entrypoint python $(IMAGE) -m pytest -p no:cacheprovider

## Throughput benchmark (20k calls, 1 vs N workers).
bench: build
	mkdir -p output
	$(DOCKER_RUN) $(IMAGE) bench --n 20000

## Audit the 10 hand-written sample calls and print each verdict.
demo: build
	mkdir -p output
	$(DOCKER_RUN) $(IMAGE) audit --input samples/calls.jsonl --out output/demo

## Continuous mode: drop *.jsonl files into ./inbox and they are audited as they arrive.
watch: build
	mkdir -p output inbox
	docker run --rm -it --user $$(id -u):$$(id -g) -v "$$(pwd)/output:/app/output" \
		-v "$$(pwd)/inbox:/app/inbox" $(IMAGE) watch --inbox /app/inbox --out /app/output/live

## Same targets without Docker (needs Python 3.13).
$(VENV):
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --require-hashes -r requirements.txt -r requirements-dev.txt

run-local: $(VENV)
	PYTHONPATH=src $(VENV)/bin/python -m voice_audit run

test-local: $(VENV)
	$(VENV)/bin/python -m pytest

bench-local: $(VENV)
	PYTHONPATH=src $(VENV)/bin/python -m voice_audit bench --n 20000

pin-base:
	docker pull python:3.13-slim
	docker image inspect python:3.13-slim --format '{{index .RepoDigests 0}}'

clean:
	rm -rf output data artifacts $(VENV) .pytest_cache .hypothesis
