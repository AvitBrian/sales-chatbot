FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# CPU-only PyTorch first, so pip does not pull the much larger CUDA build
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY salesbot ./salesbot
COPY scripts ./scripts
COPY wsgi.py .

# Trained models live in a volume at /app/artifacts (see compose.yaml)
RUN mkdir -p /app/artifacts \
 && useradd --create-home --uid 10001 salesbot && chown -R salesbot:salesbot /app
USER salesbot

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz').status==200 else 1)"

# One worker keeps a single copy of the models in memory; threads handle concurrent requests.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "--timeout", "120", "wsgi:app"]
