# =============================================================================
# Hybrid Quantum-Classical Chest X-Ray Classifier - Cloud Run Dockerfile
# =============================================================================

FROM python:3.10-slim

# Prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

# Working directory inside container
WORKDIR /app

# Install minimal OS dependencies needed for PyTorch, Pillow and OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files and model artifacts
COPY . /app

# Expose default Cloud Run / Hugging Face Spaces port
EXPOSE 7860

# Launch production server via Gunicorn
# - 1 worker to conserve memory on CPU-bound quantum statevector simulation
# - 8 threads for handling concurrent I/O requests
# - 120 seconds timeout to accommodate quantum kernel evaluations
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 120 app:app
