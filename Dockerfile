FROM python:3.15-slim@sha256:0f67aa500f18586fe4e9bb124c4431661e28e5254fddab76027fc8b8fc751b8a
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# uv: digest-pinned single-binary installer (~10x faster than pip, parallel wheels).
COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f /uv /uvx /usr/local/bin/

WORKDIR /app

# Explicit copy mode skips failed overlay hardlink probes from the cache mount.
ENV UV_LINK_MODE=copy
ENV FF_ALLOW_RUNTIME_INFERENCE=0

# Serving reads verified projections and metadata. Model execution and provider
# ingestion dependencies belong only to the offline prediction/training image.
COPY requirements-serving.txt .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system -r requirements-serving.txt

# All Python source, Flask templates/static, and per-position assets live
# under src/. data/ and src/**/outputs/models/ are fetched from S3 at startup.
COPY src/ src/

# Benchmark history JSONs power the History tab floor before S3 sync layers newer runs.
COPY benchmark_history/ benchmark_history/

# Markdown source files served by the in-app Wiki tab (/api/wiki/<slug>).
COPY README.md SETUP.md TODO.md ./
COPY docs/ docs/

# Gunicorn config — post_fork pre-warm hook.
COPY gunicorn.conf.py ./
COPY infra/ec2/README.md infra/ec2/
COPY infra/aws/README.md infra/aws/

# Verify the installed image, including successful artifact-backed API requests.
COPY scripts/check-serving-runtime.py /tmp/check-serving-runtime.py
RUN python /tmp/check-serving-runtime.py --require-absent && rm /tmp/check-serving-runtime.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready')"]

CMD ["gunicorn", "-c", "gunicorn.conf.py", "--bind", "0.0.0.0:8000", "--workers", "2", "--preload", "--timeout", "120", "--access-logfile", "-", "src.serving.app:app"]
