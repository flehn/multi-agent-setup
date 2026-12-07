FROM python:3.12-slim

ARG CLOUD_EXTRAS=aws,gcp

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache ".[${CLOUD_EXTRAS}]"

EXPOSE 8080

CMD ["uvicorn", "multi_agent_setup.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]
