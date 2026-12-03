FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install from the same committed lock as CI, including Linux CPU-only torch.
# Keep the environment outside /app so COPY and bind mounts cannot hide it.
COPY --from=ghcr.io/astral-sh/uv:0.9.30 /uv /uvx /bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/ainglys-venv \
    UV_LINK_MODE=copy \
    PATH="/opt/ainglys-venv/bin:$PATH"
COPY pyproject.toml uv.lock ./
COPY src/ ./src/
COPY projects/acca/src/ ./projects/acca/src/
RUN uv sync --locked --no-dev --no-editable --python /usr/local/bin/python \
    && uv pip check --python /opt/ainglys-venv/bin/python

FROM base AS production

COPY . .

# Run services as an unprivileged user; model artifacts have an explicit write root.
RUN useradd --system --uid 10001 --create-home appuser \
    && mkdir -p /app/models /app/quota-state /app/job-state \
    && chmod 0700 /app/quota-state /app/job-state \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/health || exit 1

# Exactly one foreground process; the optional Streamlit UI is a separate Compose service.
CMD ["uvicorn", "ai_hub.api:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS development

RUN uv sync --locked --extra dev --no-editable --python /usr/local/bin/python
COPY . .

EXPOSE 8000 8501 8888

CMD ["/bin/bash"]
