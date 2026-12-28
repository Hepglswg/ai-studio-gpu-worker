# AI Studio V1.2 Diskless Cloud GPU Worker Image (Salad Container Engine)
# Requires container group config: replicas=1, memory>=24576 (video A14B >=32768), shm_size>=4096 (video >=6144)
FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

LABEL org.opencontainers.image.source="https://github.com/Hepglswg/ai-studio-gpu-worker"
LABEL org.opencontainers.image.description="AI Studio V1.2 Diskless Ephemeral ComfyUI Worker"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    COMFYUI_COMMIT=v0.50.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ffmpeg ca-certificates curl libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Pin ComfyUI release, link /opt/ComfyUI/models -> /models, and run strictly on loopback 127.0.0.1:8188 with /dev/shm I/O
WORKDIR /opt
RUN git clone --depth 1 --branch ${COMFYUI_COMMIT} https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI && \
    pip install --no-cache-dir -r /opt/ComfyUI/requirements.txt cryptography httpx pillow && \
    mkdir -p /models && rm -rf /opt/ComfyUI/models && ln -s /models /opt/ComfyUI/models

WORKDIR /app
COPY shared /app/shared
COPY workflows /app/workflows
COPY worker/__init__.py /app/worker/__init__.py
COPY worker/gpu/__init__.py /app/worker/gpu/__init__.py
COPY worker/gpu/worker.py /app/worker/gpu/worker.py

# Disable core dumps (`ulimit -c 0`) and enforce /dev/shm ephemeral directories before launching ComfyUI + Worker daemon
CMD ["/bin/sh", "-c", "ulimit -c 0 && mkdir -p /dev/shm/ai_studio/in /dev/shm/ai_studio/out /dev/shm/ai_studio/tmp /models/checkpoints /models/loras /models/diffusion_models /models/vae /models/text_encoders && python /opt/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --input-directory /dev/shm/ai_studio/in --output-directory /dev/shm/ai_studio/out --temp-directory /dev/shm/ai_studio/tmp --disable-metadata & python -m worker.gpu.worker"]
