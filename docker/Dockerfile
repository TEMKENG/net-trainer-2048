# Multi-stage CPU-only service image (section 13, DOC-01..09)
# Base images are pinned to Python 3.12-slim; update digests during release automation.
FROM python:3.13-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra service
COPY src ./src
RUN uv sync --frozen --no-dev --extra service

FROM python:3.13-slim
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown -R app:app /data

WORKDIR /app
COPY --from=build --chown=app:app /app /app

USER app
ENV PATH="/app/.venv/bin:$PATH" \
    NETTRAINER_DATA_DIR=/data \
    DATA_DIR=/data \
    PYTHONUNBUFFERED=1

VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "nettrainer.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
