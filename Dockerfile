# Sharded top-p aggregation API — zero third-party Python dependencies.
# The service uses only the Python standard library, so the image needs no
# pip install step and builds quickly from the official slim base.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DEFAULT_SHARD_SIZE=32

WORKDIR /srv

# Bundled small CPU model (generated weights + config) and application code.
COPY app ./app
COPY model ./model
# Verification tooling + the attached long-tail sample (used by the optional
# `check` Compose profile and by `GET /v1/samples/long-tail`).
COPY scripts ./scripts
COPY examples ./examples
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=5s --timeout=5s --start-period=5s --retries=20 \
    CMD python -c "import urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); sys.exit(0 if r.status == 200 else 1)"

# The API listens on $PORT (default 8000) and serves /health, /v1/top-p,
# /v1/shards/score and /v1/aggregate.
CMD ["python", "-m", "app.server"]
