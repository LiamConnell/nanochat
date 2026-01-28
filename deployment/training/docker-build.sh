#!/bin/bash
# =============================================================================
# Build and push nanochat training container to Artifact Registry
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Load environment variables if .env exists
if [ -f "$SCRIPT_DIR/../.env" ]; then
    source "$SCRIPT_DIR/../.env"
fi

# Configuration
PROJECT_ID="${GCP_PROJECT_ID:-nanochat-training}"
REGION="${GCP_REGION:-us-central1}"
REPO_NAME="nanochat"
IMAGE_NAME="training"
TAG="${1:-latest}"

REGISTRY="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}"
FULL_IMAGE_NAME="${REGISTRY}/${IMAGE_NAME}:${TAG}"

echo "Building nanochat training container..."
echo "  Project root: $PROJECT_ROOT"
echo "  Image: $FULL_IMAGE_NAME"

# Ensure docker is authenticated
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet

# Build the container from project root
cd "$PROJECT_ROOT"
docker build \
    -f deployment/training/Dockerfile \
    -t "$FULL_IMAGE_NAME" \
    .

echo ""
echo "Pushing to Artifact Registry..."
docker push "$FULL_IMAGE_NAME"

echo ""
echo "Container pushed successfully!"
echo "  Image URI: $FULL_IMAGE_NAME"
echo ""
echo "Use this in your config files:"
echo "  container:"
echo "    image_uri: $FULL_IMAGE_NAME"
