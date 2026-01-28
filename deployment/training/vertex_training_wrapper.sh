#!/bin/bash
# =============================================================================
# Vertex AI Training Wrapper for nanochat
# =============================================================================
# This script is the entrypoint for Vertex AI training jobs.
# It handles:
#   - Activating the virtual environment
#   - Downloading data and checkpoints from GCS
#   - Running the training command
#   - Uploading results back to GCS
#   - Checkpoint resume on preemption/restart
# =============================================================================

set -euo pipefail

echo "=========================================="
echo "nanochat Vertex AI Training Wrapper"
echo "=========================================="
echo "Start time: $(date)"

# Activate virtual environment
source /workspace/nanochat/.venv/bin/activate

# Set up nanochat base directory
export NANOCHAT_BASE_DIR="${AIP_MODEL_DIR:-/workspace/.cache/nanochat}"
mkdir -p "$NANOCHAT_BASE_DIR"
echo "NANOCHAT_BASE_DIR: $NANOCHAT_BASE_DIR"

# =============================================================================
# Download Data from GCS
# =============================================================================

# Download training data shards
if [ -n "${DATA_GCS_PATH:-}" ]; then
    echo ""
    echo "Downloading training data from $DATA_GCS_PATH..."
    mkdir -p "$NANOCHAT_BASE_DIR/data_shards"
    gsutil -m cp -r "$DATA_GCS_PATH/*" "$NANOCHAT_BASE_DIR/data_shards/" || {
        echo "Warning: Failed to download training data"
    }
fi

# Download tokenizer
if [ -n "${TOKENIZER_GCS_PATH:-}" ]; then
    echo ""
    echo "Downloading tokenizer from $TOKENIZER_GCS_PATH..."
    gsutil -m cp -r "$TOKENIZER_GCS_PATH/*" "$NANOCHAT_BASE_DIR/" || {
        echo "Warning: Failed to download tokenizer"
    }
fi

# =============================================================================
# Checkpoint Resume Logic
# =============================================================================

RESUME_ARGS=""

if [ -n "${CHECKPOINT_GCS_PATH:-}" ]; then
    echo ""
    echo "Checking for existing checkpoints in $CHECKPOINT_GCS_PATH..."

    # Try to find the latest checkpoint step
    LATEST_CHECKPOINT=$(gsutil ls "${CHECKPOINT_GCS_PATH}/model_*.pt" 2>/dev/null | sort -V | tail -1 || echo "")

    if [ -n "$LATEST_CHECKPOINT" ]; then
        # Extract step number from model_XXXXXX.pt
        STEP_NUM=$(basename "$LATEST_CHECKPOINT" | sed 's/model_\([0-9]*\)\.pt/\1/' | sed 's/^0*//')

        if [ -n "$STEP_NUM" ] && [ "$STEP_NUM" -gt 0 ]; then
            echo "Found checkpoint at step $STEP_NUM, downloading for resume..."

            # Determine checkpoint directory type from path
            if [[ "$CHECKPOINT_GCS_PATH" == *"base_checkpoints"* ]]; then
                LOCAL_CKPT_DIR="$NANOCHAT_BASE_DIR/base_checkpoints"
            elif [[ "$CHECKPOINT_GCS_PATH" == *"mid_checkpoints"* ]]; then
                LOCAL_CKPT_DIR="$NANOCHAT_BASE_DIR/mid_checkpoints"
            elif [[ "$CHECKPOINT_GCS_PATH" == *"chatsft_checkpoints"* ]]; then
                LOCAL_CKPT_DIR="$NANOCHAT_BASE_DIR/chatsft_checkpoints"
            else
                LOCAL_CKPT_DIR="$NANOCHAT_BASE_DIR/checkpoints"
            fi

            mkdir -p "$LOCAL_CKPT_DIR"
            gsutil -m cp -r "$CHECKPOINT_GCS_PATH/*" "$LOCAL_CKPT_DIR/"

            RESUME_ARGS="--resume-from-step=$STEP_NUM"
            echo "Will resume training from step $STEP_NUM"
        fi
    else
        echo "No existing checkpoints found, starting fresh"
    fi
fi

# =============================================================================
# WandB Configuration
# =============================================================================

if [ -n "${WANDB_API_KEY:-}" ]; then
    echo ""
    echo "Configuring WandB..."
    wandb login --relogin "$WANDB_API_KEY" 2>/dev/null || echo "WandB login failed, continuing without WandB"
fi

# =============================================================================
# Run Training
# =============================================================================

# Number of GPUs
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

echo ""
echo "=========================================="
echo "Starting Training"
echo "=========================================="
echo "GPUs: $NPROC_PER_NODE"
echo "Command: $@"
echo "Resume args: $RESUME_ARGS"
echo ""

# Execute the training command
set +e  # Don't exit on error, we want to upload results first
torchrun --standalone --nproc_per_node="$NPROC_PER_NODE" "$@" $RESUME_ARGS
TRAINING_EXIT_CODE=$?
set -e

echo ""
echo "Training completed with exit code: $TRAINING_EXIT_CODE"

# =============================================================================
# Upload Results to GCS
# =============================================================================

# Trap to ensure upload happens even on failure
upload_results() {
    if [ -n "${OUTPUT_GCS_PATH:-}" ]; then
        echo ""
        echo "=========================================="
        echo "Uploading Results to GCS"
        echo "=========================================="

        # Upload base checkpoints
        if [ -d "$NANOCHAT_BASE_DIR/base_checkpoints" ]; then
            echo "Uploading base_checkpoints..."
            gsutil -m cp -r "$NANOCHAT_BASE_DIR/base_checkpoints" "$OUTPUT_GCS_PATH/" || echo "Warning: Failed to upload base_checkpoints"
        fi

        # Upload mid checkpoints
        if [ -d "$NANOCHAT_BASE_DIR/mid_checkpoints" ]; then
            echo "Uploading mid_checkpoints..."
            gsutil -m cp -r "$NANOCHAT_BASE_DIR/mid_checkpoints" "$OUTPUT_GCS_PATH/" || echo "Warning: Failed to upload mid_checkpoints"
        fi

        # Upload SFT checkpoints
        if [ -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints" ]; then
            echo "Uploading chatsft_checkpoints..."
            gsutil -m cp -r "$NANOCHAT_BASE_DIR/chatsft_checkpoints" "$OUTPUT_GCS_PATH/" || echo "Warning: Failed to upload chatsft_checkpoints"
        fi

        # Upload reports
        if [ -d "$NANOCHAT_BASE_DIR/report" ]; then
            echo "Uploading report..."
            gsutil -m cp -r "$NANOCHAT_BASE_DIR/report" "$OUTPUT_GCS_PATH/" || echo "Warning: Failed to upload report"
        fi

        echo "Upload complete!"
    fi
}

# Always try to upload, even on failure
trap upload_results EXIT

echo ""
echo "=========================================="
echo "Training Wrapper Complete"
echo "=========================================="
echo "End time: $(date)"
echo "Exit code: $TRAINING_EXIT_CODE"

exit $TRAINING_EXIT_CODE
