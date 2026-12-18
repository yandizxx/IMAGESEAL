# syntax=docker/dockerfile:1
FROM python:3.11-slim AS runtime

ARG EXTRAS=core

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY eval ./eval

RUN pip install --upgrade pip && \
    if [ "$EXTRAS" = "core" ]; then \
      pip install .; \
    else \
      pip install ".[$EXTRAS]"; \
    fi && \
    useradd --create-home --shell /usr/sbin/nologin imageseal && \
    mkdir -p /data/in /data/out && \
    chown -R imageseal:imageseal /app /data

USER imageseal

HEALTHCHECK --interval=60s --timeout=10s --retries=2 \
  CMD imageseal list-presets >/dev/null 2>&1 || exit 1

ENTRYPOINT ["imageseal"]
CMD ["list-presets"]
