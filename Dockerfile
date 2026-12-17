# syntax=docker/dockerfile:1
FROM python:3.12-slim@sha256:4840d514c583a4d3d8cad3940e68dee6f0f6f3635c12fcd0a3d74c21a5b93a54

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=5000 \
    CV_ENGINE_JOBS_DIR=/data/jobs \
    CV_ENGINE_ACCESS_MODE=local

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libreoffice-writer fonts-noto-core fonts-crosextra-carlito poppler-utils \
    tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 cvengine \
    && useradd --uid 10001 --gid 10001 --create-home cvengine \
    && mkdir -p /data/jobs \
    && chown -R cvengine:cvengine /data

COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock

COPY . .
RUN pip install --no-cache-dir --no-deps .
USER 10001:10001
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/ready', timeout=3)"
CMD ["python", "web_app.py"]
