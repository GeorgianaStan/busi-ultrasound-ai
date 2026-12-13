# Imagine pentru servirea modelului (API + interfață web), construită cu uv.
# Modelul antrenat (artifacts/) e montat ca volum (vezi docker-compose.yml).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
WORKDIR /app

# 1. Doar dependențele (strat păstrat în cache cât timp uv.lock nu se schimbă)
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2. Codul proiectului
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-dev

RUN useradd --create-home appuser && mkdir -p /app/data /app/artifacts && chown -R appuser /app
USER appuser

ENV PATH="/app/.venv/bin:$PATH" BUSI_ARTIFACTS_DIR=/app/artifacts BUSI_DB_URL=sqlite:////app/data/predictions.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/health')"
CMD ["uvicorn", "busi.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
