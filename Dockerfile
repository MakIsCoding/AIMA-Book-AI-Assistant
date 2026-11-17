# Production image: React UI + FastAPI + prebuilt book indexes, CPU only (works on ARM64 and x86_64).
# Build after running ingestion + indexing locally:   docker build -t book-study-desk .

FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.hf DEVICE=cpu HOST=0.0.0.0 PORT=8000
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
# Bake the models into the image so a cold start never downloads 4 GB.
ARG EMBED_MODEL=BAAI/bge-m3
ARG RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
ENV EMBED_MODEL=${EMBED_MODEL} RERANK_MODEL=${RERANK_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; import os; SentenceTransformer(os.environ['EMBED_MODEL']); CrossEncoder(os.environ['RERANK_MODEL'])"
COPY bookrag/ bookrag/
COPY books/ books/
# Only the built artifacts are needed at runtime (not the raw PDF), unless page images are enabled.
COPY data/books/ data/books/
COPY --from=web /web/dist frontend/dist
RUN useradd -m app && mkdir -p /app/data/cache && chown -R app /app/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["python", "-m", "uvicorn", "bookrag.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
