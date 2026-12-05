IMAGE := illiquid-pricer

.PHONY: run docker-build test local price fetch-data

# one command: build image, run invariant tests + end-to-end backtest, report lands in ./reports
run: docker-build
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

docker-build:
	docker build -t $(IMAGE) .

test:
	python -m pytest

local:
	PYTHONPATH=src python -m illiquid_pricer run

price:
	PYTHONPATH=src python -m illiquid_pricer price --bond-id SIM00042

fetch-data:
	PYTHONPATH=src python -m illiquid_pricer fetch-data
