FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /usr/local/bin/
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && \
    rm -rf /var/lib/apt/lists/*
ENV UV_LINK_MODE=copy UV_INDEX_STRATEGY=unsafe-best-match
COPY requirements.txt requirements-maintenance.txt ./
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system -r requirements-maintenance.txt
COPY src/ src/
# This file belongs to the producer fingerprint and must exist in both runtimes.
COPY .github/workflows/refresh-splits.yml .github/workflows/refresh-splits.yml
ARG SOURCE_SHA
RUN python -m src.maintenance.image_metadata --source-sha "$SOURCE_SHA"
ENV FF_DEVICE=cpu NFLREADPY_CACHE=off
RUN python -c "import src.maintenance.worker, src.prediction.historical, src.prediction.upcoming"
ENTRYPOINT ["python", "-m", "src.maintenance.worker"]
