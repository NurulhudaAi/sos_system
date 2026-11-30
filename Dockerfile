# ==============================================================================
# Dockerfile for SOS Detection System & Model Server
# ==============================================================================
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    APP_ENV=production

# Configurable PyTorch wheel index (defaults to CPU; override with cu121 for NVIDIA GPU servers)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
# Keep in sync with requirements.txt
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.2
# UID/GID the services run as. Match the owner of the host's bind-mounted
# logs/ alerts/ models/ folders (see README "Running with Docker").
ARG APP_UID=1000
ARG APP_GID=1000

WORKDIR /app

# Install system dependencies (OpenCV headless dependencies, FFmpeg, headless VLC, build tools for lap)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    ffmpeg \
    vlc-bin \
    vlc-plugin-base \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    fonts-noto-core \
    fonts-noto-extra \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and pre-install build prerequisites
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Pre-install PyTorch from configurable index URL (CPU by default, or CUDA via --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121)
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url ${TORCH_INDEX_URL}

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # Compilers are only needed to build wheels (lap); do not ship them.
    && apt-get purge -y --auto-remove build-essential python3-dev \
    && rm -rf /var/lib/apt/lists/*

# MediaPipe (HandSOSDetector) needs EGL/GLES at import time even on CPU.
# Without these, Hand SOS is silently disabled inside the container
# ("libEGL.so.1: cannot open shared object file").
RUN apt-get update && apt-get install -y --no-install-recommends \
    libegl1 \
    libgles2 \
    && rm -rf /var/lib/apt/lists/*

# Copy source code and default configuration
COPY . .

# Ensure runtime directories exist and run as an unprivileged user
RUN groupadd --gid ${APP_GID} app \
    && useradd --uid ${APP_UID} --gid ${APP_GID} --create-home --shell /usr/sbin/nologin app \
    && mkdir -p logs/snapshots logs/heartbeat alerts \
    && chown -R app:app /app
USER app

# Expose Model Server (FastAPI) and Default Streaming port
EXPOSE 8000 8081

# Default command: launch the model server
CMD ["python3", "model_server.py"]
