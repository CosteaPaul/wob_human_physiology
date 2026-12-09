# Clean upstream image for both Tier 1 (`marimo run`) and Tier 2 (`marimo edit` + BYO-AI)
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        libgomp1 \
        libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY models /app/models
COPY utils /app/utils
COPY wob_physio /app/wob_physio
COPY notebooks /app/notebooks
COPY tests /app/tests
COPY .marimo.toml AGENTS.md /app/

RUN uv venv /opt/venv --python 3.12 \
    && uv pip install --python /opt/venv/bin/python ".[ai,dev]" \
    && rm -rf /root/.cache/uv /root/.cache/pip

EXPOSE 5000

CMD ["marimo", "run", "notebooks/vo2max_planner.py", "--host", "0.0.0.0", "--port", "5000"]
