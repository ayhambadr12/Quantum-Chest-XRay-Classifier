# =============================================================================
# Hybrid Quantum-Classical Chest X-Ray Classifier - Production Dockerfile
# =============================================================================

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Minimal OS dependencies (OpenMP runtime for PyTorch/scikit-learn, curl for probes)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch and TorchVision first to avoid large CUDA wheels
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.5.1 torchvision==0.20.1

# Install pinned deployment dependencies (keeping CPU torch/torchvision)
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# Pre-download TorchXRayVision DenseNet-121 weights at build time
RUN python -c "import torchxrayvision as xrv; xrv.models.DenseNet(weights='densenet121-res224-all')"

# Copy standalone deployment files and saved model artifacts
COPY . /app

EXPOSE 7860

# Single worker with extended timeout for statevector kernel & CNN initialization
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 180 app:app
