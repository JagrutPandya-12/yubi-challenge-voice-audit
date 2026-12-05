# Reproducible container for the voice agent safety audit.
# Base image: pin to a digest for full reproducibility, e.g.
#   FROM python:3.13-slim@sha256:<digest>
# (run `make pin-base` to print the digest of your local image).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/.hypothesis

WORKDIR /app

# Dependencies first (cached layer). --require-hashes makes pip refuse any
# package whose hash differs from the lockfile.
COPY requirements.txt requirements-dev.txt ./
RUN pip install --require-hashes -r requirements.txt -r requirements-dev.txt

COPY pyproject.toml ./
COPY config ./config
COPY src ./src
COPY samples ./samples
COPY tests ./tests

# Run as a non-root user. Output folders are writable by any UID so the
# Makefile can run the container as the host user.
RUN useradd --create-home --uid 10001 auditor \
    && mkdir -p data artifacts output inbox \
    && chmod 0777 data artifacts output inbox

USER auditor

ENTRYPOINT ["python", "-m", "voice_audit"]
CMD ["run"]
