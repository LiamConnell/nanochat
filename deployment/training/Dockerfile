# =============================================================================
# nanochat Training Container
# =============================================================================
# Optimized for Vertex AI training on H100/A100 GPUs
# =============================================================================

FROM pytorch/pytorch:2.5.1-cuda12.6-cudnn9-devel

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install uv for fast Python package management
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Set working directory
WORKDIR /workspace

# Copy project files
COPY . /workspace/nanochat

WORKDIR /workspace/nanochat

# Install dependencies with uv
RUN uv venv && uv sync --extra gpu --index-url https://pypi.org/simple/

# Install Flash Attention 3 (optional, for H100/H200)
# Uncomment if FA3 is available and needed:
# RUN .venv/bin/pip install flash-attn --no-build-isolation

# Environment setup
ENV OMP_NUM_THREADS=1
ENV PYTHONUNBUFFERED=1
ENV NANOCHAT_BASE_DIR=/workspace/.cache/nanochat

# Make the wrapper script executable
RUN chmod +x /workspace/nanochat/deployment/training/vertex_training_wrapper.sh

# Default entrypoint
ENTRYPOINT ["/workspace/nanochat/deployment/training/vertex_training_wrapper.sh"]
