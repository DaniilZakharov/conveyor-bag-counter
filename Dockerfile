# Multi-stage Dockerfile for Conveyor Bag Counter (ONNX Runtime, no PyTorch/MMDet)
# Targets:
#   - runtime-cpu (default): minimal python:3.11-slim CPU image
#   - runtime-gpu: NVIDIA CUDA 12.4 + cuDNN runtime image with onnxruntime-gpu

# =============================================================================
# 1. GPU Builder & Runtime (target: runtime-gpu)
# =============================================================================
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS builder-gpu

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN uv venv /opt/venv --python /usr/bin/python3 && \
    uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt && \
    uv pip install --python /opt/venv/bin/python --no-cache -r requirements.txt && \
    uv pip uninstall --python /opt/venv/bin/python onnxruntime && \
    uv pip install --python /opt/venv/bin/python --no-cache "onnxruntime-gpu>=1.19.0"


FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS runtime-gpu

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DETECTOR_BACKEND=onnx \
    DEVICE=cuda \
    MODEL_ONNX_PATH=/app/models/rtmdet_tiny_bag.onnx

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-gpu /opt/venv /opt/venv

RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/models /app/data/uploads /app/data/outputs /app/data/db /app/data/active_learning && \
    chown -R appuser:appuser /app

# Store bundled ONNX model outside /app/data so host data bind-mounts never shadow it
COPY --chown=appuser:appuser config /app/config
COPY --chown=appuser:appuser src /app/src
COPY --chown=appuser:appuser data/models/rtmdet_tiny_bag.onnx /app/models/rtmdet_tiny_bag.onnx

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]


# =============================================================================
# 2. CPU Builder & Minimal Default Runtime (target: runtime-cpu)
# =============================================================================
FROM python:3.11-slim AS builder-cpu

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

COPY pyproject.toml uv.lock ./
RUN uv venv /opt/venv && \
    uv export --frozen --no-dev --no-hashes --no-emit-project -o requirements.txt && \
    uv pip install --python /opt/venv/bin/python --no-cache -r requirements.txt


FROM python:3.11-slim AS runtime-cpu

WORKDIR /app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DETECTOR_BACKEND=onnx \
    DEVICE=cpu \
    MODEL_ONNX_PATH=/app/models/rtmdet_tiny_bag.onnx

# Runtime system libraries: ffmpeg for H.264, libglib2.0-0 for OpenCV headless, libgomp1 for ORT
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder-cpu /opt/venv /opt/venv

RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/models /app/data/uploads /app/data/outputs /app/data/db /app/data/active_learning && \
    chown -R appuser:appuser /app

# Store bundled ONNX model outside /app/data so host data bind-mounts never shadow it
COPY --chown=appuser:appuser config /app/config
COPY --chown=appuser:appuser src /app/src
COPY --chown=appuser:appuser data/models/rtmdet_tiny_bag.onnx /app/models/rtmdet_tiny_bag.onnx

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
