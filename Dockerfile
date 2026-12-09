# Stage 1: Build code-split React + Vite + MapLibre/Leaflet SPA
FROM node:22-alpine AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund
COPY frontend/ .
ARG VITE_API_BASE_URL=/api
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN npm run build

# Stage 2: Python 3.12 CPU PyTorch + GDAL/GeoPandas + FastAPI Production Runtime
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    DEBUG=false \
    PORT=8000 \
    PIPELINE_MAX_WORKERS=1 \
    SERVE_FRONTEND_DIST=true \
    FRONTEND_DIST_DIR=/app/frontend/dist \
    DATA_DIR=/app/data \
    UPLOAD_DIR=/app/data/uploads \
    OUTPUT_DIR=/app/data/outputs \
    MODEL_DIR=/app/data/models \
    SAM_CHECKPOINT_PATH=/app/data/models/sam_vit_b_01ec64.pth \
    DATABASE_URL=sqlite:////app/data/cadastral.db

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gdal-bin \
    libgdal-dev \
    libgl1 \
    libglib2.0-0 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url ${TORCH_INDEX_URL} "torch>=2.13.0" "torchvision>=0.28.0" && \
    pip install --no-cache-dir -r requirements.txt

COPY core_pipeline ./core_pipeline
COPY backend ./backend
COPY scripts ./scripts
COPY qgis_styles ./qgis_styles
COPY alembic.ini .
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN groupadd -r appuser && \
    useradd -r -g appuser -m appuser && \
    mkdir -p /app/data/uploads /app/data/outputs /app/data/models && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD sh -c "curl -fsS http://127.0.0.1:${PORT:-8000}/health || exit 1"

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
