# Gzamkvlevi web app. The models run in the separate "ollama" service (see docker-compose.yml).
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# code + downloaded laws + the built search index (data/raw, data/chroma); conversations live in a volume
COPY agent agent
COPY scripts scripts
COPY web web
COPY data/raw data/raw
COPY data/chroma data/chroma

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "web.main:app", "--host", "0.0.0.0", "--port", "8000"]
