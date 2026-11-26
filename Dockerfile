FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    TMPDIR=/tmp \
    MPLCONFIGDIR=/tmp/mpl \
    YOLO_MODEL_PATH=/app/models/yolov8n.onnx

WORKDIR /app

# Install minimal system dependencies for headless OpenCV, ONNX Runtime, and health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Pre-download locked YOLOv8n ONNX model artifact with resilient fallback
RUN mkdir -p /app/models && \
    (curl -fsSL --retry 2 --connect-timeout 10 --max-time 90 \
      -o /app/models/yolov8n.onnx \
      "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx" \
    || rm -f /app/models/yolov8n.onnx)

# Copy backend source and knowledge base
COPY rules.md /app/rules.md
COPY app /app/app

# Create non-root user (UID 1000) and assign ownership
RUN useradd -m -u 1000 -s /bin/bash appuser && \
    mkdir -p /tmp/hf /tmp/ultralytics /tmp/mpl && \
    chown -R 1000:1000 /app /tmp/hf /tmp/ultralytics /tmp/mpl

USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
