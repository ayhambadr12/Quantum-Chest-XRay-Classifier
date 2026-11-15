#!/bin/bash
# =============================================================================
# Deploy Hybrid Quantum-Classical Chest X-Ray Classifier to GCP Cloud Run
# =============================================================================

set -e

# Configuration variables (can be overridden via environment variables)
PROJECT_ID="${GCP_PROJECT_ID:-your-gcp-project-id}"
SERVICE_NAME="${GCP_SERVICE_NAME:-chest-xray-classifier}"
REGION="${GCP_REGION:-us-central1}"
IMAGE_TAG="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"

echo "=========================================================="
echo "Deploying Chest X-Ray Classifier API to GCP Cloud Run"
echo "=========================================================="
echo "Project ID   : ${PROJECT_ID}"
echo "Service Name : ${SERVICE_NAME}"
echo "Region       : ${REGION}"
echo "Image Tag    : ${IMAGE_TAG}"
echo "=========================================================="

# Check if PROJECT_ID was set
if [ "${PROJECT_ID}" = "your-gcp-project-id" ]; then
    echo "[!] Warning: PROJECT_ID is set to 'your-gcp-project-id'."
    echo "    Please export GCP_PROJECT_ID='my-real-project-id' or edit this script before running."
    read -p "Do you want to continue anyway? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Set active project
echo "[1/3] Setting Google Cloud active project..."
gcloud config set project "${PROJECT_ID}"

# Build and push Docker image using Google Cloud Build
echo "[2/3] Submitting build to Google Cloud Build..."
# Navigate to the deploy directory where Dockerfile resides
cd "$(dirname "$0")"
gcloud builds submit --tag "${IMAGE_TAG}"

# Deploy container image to Google Cloud Run
echo "[3/3] Deploying container to Cloud Run..."
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE_TAG}" \
  --platform managed \
  --region "${REGION}" \
  --memory 4Gi \
  --cpu 2 \
  --timeout 120 \
  --allow-unauthenticated \
  --port 8080

echo ""
echo "=========================================================="
echo "Deployment Successful!"
echo "Service URL:"
gcloud run services describe "${SERVICE_NAME}" --region "${REGION}" --format 'value(status.url)'
echo "=========================================================="
