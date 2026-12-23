# Vision-language model backend.
#
# Same shape as ml_backends/sam/Dockerfile, with one deliberate difference: SAM
# installs the CPU torch wheel even though its compose service reserves a GPU.
# A VLM on CPU is far too slow to sample video with, so this image pulls the
# CUDA build.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# DEBIAN_MIRROR: cloudfront.debian.net is an official Debian CDN served over HTTPS.
# Override with --build-arg DEBIAN_MIRROR=https://deb.debian.org if you prefer.
ARG DEBIAN_MIRROR=https://cloudfront.debian.net
RUN sed -i -E "s|https?://deb\\.debian\\.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        git \
        libglib2.0-0 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# cu128: the cu124 index stops at torch 2.6. The host driver runs CUDA 13.x,
# so cu128 wheels load. (This was tried while chasing segfaults under Gemma 4
# 31B; those turned out to be the host CPU, not torch -- see vlm/service.py.)
COPY ml_backends/vlm/requirements.txt .
RUN pip install --upgrade pip \
    && pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    && pip install -r requirements.txt

COPY ml_backends ./ml_backends

EXPOSE 9091

# HF_HOME/HF_HUB_OFFLINE come from compose; models are read from data/hf_cache/hub.
CMD ["uvicorn", "ml_backends.vlm.service:app", "--host", "0.0.0.0", "--port", "9091"]
