FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    HF_HOME=/tmp/hf \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    TMPDIR=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    YOLO_MODEL_PATH=/app/models/yolo26s.onnx \
    PORT=10000

WORKDIR /app

# Install minimal system dependencies for headless OpenCV and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight CPU-only Python dependencies and strip any transitive GUI opencv-python bloat
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt && \
    (pip uninstall -y opencv-python 2>/dev/null || true) && \
    pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

# Pre-download YOLO26s ONNX model artifact with resilient fallback
RUN mkdir -p /app/models && \
    (curl -fsSL --retry 2 --connect-timeout 10 --max-time 90 \
      -o /app/models/yolo26s.onnx \
      "https://huggingface.co/prithivMLmods/YOLO26-ONNX/resolve/main/yolo26s/yolo26s.onnx" \
    || curl -fsSL --retry 2 --connect-timeout 10 --max-time 90 \
      -o /app/models/yolo26s.onnx \
      "https://huggingface.co/zwh20081/yolo26-onnx/resolve/main/yolo26s.onnx" \
    || rm -f /app/models/yolo26s.onnx)

# Copy backend source and public knowledge base (seeded into pgvector Row #1)
COPY rules.md /app/rules.md
COPY app /app/app

# Create non-root user (UID 1000) and assign writable /tmp caches
RUN useradd -m -u 1000 -s /bin/bash appuser && \
    mkdir -p /tmp/hf /tmp/ultralytics /tmp/mpl && \
    chown -R 1000:1000 /app /tmp/hf /tmp/ultralytics /tmp/mpl

USER 1000

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD sh -c 'curl -fsS http://127.0.0.1:${PORT:-10000}/health || exit 1'

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1 --limit-concurrency 20 --timeout-keep-alive 15"]
