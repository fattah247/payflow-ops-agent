# The agent's HTTP API (ops-agent serve). Base images are pinned by tag and digest.
FROM ghcr.io/astral-sh/uv:0.9.28@sha256:59240a65d6b57e6c507429b45f01b8f2c7c0bbeee0fb697c41a39c6a8e3a4cfb AS uv

FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# --build-arg WITH_RETRIEVAL=1 adds search_runbooks (sentence-transformers and torch, several GB).
ARG WITH_RETRIEVAL=0
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN extras=""; [ "$WITH_RETRIEVAL" = "1" ] && extras="--extra retrieval"; \
    uv sync --locked --no-dev --no-install-project $extras
COPY src ./src
RUN extras=""; [ "$WITH_RETRIEVAL" = "1" ] && extras="--extra retrieval"; \
    uv sync --locked --no-dev --no-editable $extras

FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN groupadd --system ops && useradd --system --gid ops --uid 10001 --home-dir /app ops
WORKDIR /app
# The environment stays owned by root, so the running agent can't change its own code.
COPY --from=build /app/.venv /app/.venv
# Traces and the embedding model cache (WITH_RETRIEVAL=1) are the only writable paths.
RUN mkdir /app/traces /app/model-cache && chown ops:ops /app/traces /app/model-cache
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/model-cache \
    TRACE_DIR=/app/traces \
    OPS_AGENT_IN_CONTAINER=true \
    OPS_AGENT_API_HOST=0.0.0.0 \
    OPS_AGENT_API_PORT=8000
USER ops
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
ENTRYPOINT ["ops-agent"]
CMD ["serve"]
