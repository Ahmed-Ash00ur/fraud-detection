# One image for every program of the live system. CPU only, without PyTorch.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# The libraries change rarely, so they get a layer of their own.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
COPY README.md ./
COPY src src
RUN uv sync --locked --no-dev

FROM python:3.12-slim
# LightGBM needs OpenMP.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 fraud && install -d -o fraud -g fraud /app/data
WORKDIR /app
COPY --from=build /app /app
COPY configs configs
COPY .streamlit .streamlit
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1
USER fraud
