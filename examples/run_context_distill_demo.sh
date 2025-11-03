#!/bin/bash
# Demo script for context distillation
# This shows how to distill a conversation into a model

set -e  # Exit on error

echo "================================"
echo "Context Distillation Demo"
echo "================================"
echo ""

# Check if we have a conversation file
CONV_FILE="${1:-examples/sample_conversation.jsonl}"

if [ ! -f "$CONV_FILE" ]; then
    echo "Error: Conversation file not found: $CONV_FILE"
    echo "Usage: bash examples/run_context_distill_demo.sh [conversation_file.jsonl]"
    exit 1
fi

echo "Using conversation file: $CONV_FILE"
echo ""

# Set up environment
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
echo "Cache directory: $NANOCHAT_BASE_DIR"
echo ""

# Check if we have a trained model
if [ ! -d "$NANOCHAT_BASE_DIR/chatsft_checkpoints" ]; then
    echo "Warning: No SFT checkpoint found. You need to train a model first."
    echo "Run: bash speedrun.sh"
    echo ""
    echo "For demo purposes, we'll try to use a base model instead..."
    SOURCE_MODEL="base"
else
    SOURCE_MODEL="sft"
fi

# Activate virtualenv if needed
if [ -d ".venv" ]; then
    echo "Activating virtualenv..."
    source .venv/bin/activate
fi

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
    echo "Found $GPU_COUNT GPU(s)"

    if [ "$GPU_COUNT" -ge 8 ]; then
        echo "Running distributed training on 8 GPUs..."
        TRAIN_CMD="torchrun --standalone --nproc_per_node=8 -m scripts.context_distill --"
    else
        echo "Running on single GPU..."
        TRAIN_CMD="python -m scripts.context_distill"
    fi
else
    echo "No GPU found, running on CPU (will be slow)..."
    TRAIN_CMD="python -m scripts.context_distill"
fi

echo ""
echo "Starting context distillation..."
echo "This will:"
echo "  1. Parse the conversation into atomic facts"
echo "  2. Generate questions about the conversation"
echo "  3. Collect teacher model responses (with conversation context)"
echo "  4. Train student model to match teacher (without context)"
echo ""

# Run distillation with reasonable demo settings
$TRAIN_CMD \
    --context_file="$CONV_FILE" \
    --source="$SOURCE_MODEL" \
    --output_name="demo" \
    --k_per_item=2 \
    --max_questions=100 \
    --num_epochs=2 \
    --device_batch_size=2 \
    --target_examples_per_step=8 \
    --eval_every=10 \
    --use_curriculum=True

echo ""
echo "================================"
echo "Distillation Complete!"
echo "================================"
echo ""
echo "The distilled model has been saved to:"
echo "  $NANOCHAT_BASE_DIR/context_distill_checkpoints/"
echo ""
echo "To test the model, you can use:"
echo "  python -m scripts.chat_cli"
echo ""
echo "Then load the distilled checkpoint and ask questions about the conversation!"
