# ──────────────────────────────────────────────────────────────────────────────
# LLaVA Production API — Dockerfile
# ──────────────────────────────────────────────────────────────────────────────
# Build:
#   docker build -t llava-api:latest .
#
# Run (GPU):
#   docker run --gpus all -p 8000:8000 \
#     -e LLAVA_MODEL_ID=llava-hf/llava-v1.6-mistral-7b-hf \
#     -e LLAVA_QUANT_MODE=int4 \
#     -e LLAVA_API_KEYS=your-secret-key \
#     -v ~/.cache/huggingface:/root/.cache/huggingface \
#     llava-api:latest
#
# Run (CPU only):
#   docker run -p 8000:8000 -e LLAVA_QUANT_MODE=none llava-api:latest

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

LABEL maintainer="LLaVA Pipeline"
LABEL version="1.0.0"
LABEL description="Production LLaVA Vision API"

# ── System dependencies ────────────────────────────────────────────────────────
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/pip    pip    /usr/bin/pip3       1

# ── Python dependencies ────────────────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt .

# Install PyTorch with CUDA 12.1
RUN pip install --no-cache-dir \
    torch==2.2.2+cu121 torchvision==0.17.2+cu121 \
    --index-url https://download.pytorch.org/whl/cu121

RUN pip install --no-cache-dir -r requirements.txt

# ── Application code ───────────────────────────────────────────────────────────
COPY src/      ./src/
COPY configs/  ./configs/
COPY scripts/  ./scripts/

# ── HuggingFace cache (mount at runtime for persistence) ───────────────────────
ENV HF_HOME=/root/.cache/huggingface
VOLUME ["/root/.cache/huggingface"]

# ── Environment defaults (override at runtime) ────────────────────────────────
ENV LLAVA_MODEL_ID=llava-hf/llava-v1.6-mistral-7b-hf
ENV LLAVA_QUANT_MODE=int4
ENV LLAVA_API_KEYS=dev-key-123
ENV LLAVA_MAX_TOKENS=512
ENV LLAVA_ENABLE_MED=true
ENV LLAVA_LOG_LEVEL=INFO
ENV LLAVA_RATE_LIMIT_RPM=60

# ── Health check ───────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

# ── Expose port ────────────────────────────────────────────────────────────────
EXPOSE 8000

# ── Entrypoint ─────────────────────────────────────────────────────────────────
CMD ["uvicorn", "src.api_server:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info", \
     "--timeout-keep-alive", "60"]
