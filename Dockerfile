# Illiquid bond valuation engine: reproducible build, offline run.
FROM python:3.13.14-slim@sha256:9662417aace5ae7b8e2609cce472b72a8958e134ba372808abe9cc1a0c0125e6

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MPLBACKEND=Agg

WORKDIR /app
COPY requirements.txt .
RUN pip install --only-binary=:all: -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# verify vendored market data integrity at build time
RUN cd data/raw && sha256sum -c ../SHA256SUMS

# default: tests (invariants) then the end-to-end backtest + report into /app/reports
CMD ["sh", "-c", "python -m pytest && python -m illiquid_pricer run"]
