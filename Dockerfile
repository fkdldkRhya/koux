FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KOUX_HOST=0.0.0.0 \
    KOUX_PORT=8000 \
    KOUX_HOME=/data/koux

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

# Core + lightweight ONNX gate runtime (no torch/transformers/mlx)
RUN pip install --no-cache-dir ".[gate]" \
    && useradd --create-home --uid 10001 koux \
    && mkdir -p /data/koux \
    && chown -R koux:koux /app /data/koux

USER koux

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["koux", "serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8000"]
