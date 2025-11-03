# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

nanochat is a full-stack implementation of a ChatGPT-like LLM in a minimal, hackable codebase. The project covers the entire pipeline: tokenization, pretraining, finetuning (midtraining + SFT), evaluation, inference, and web serving.

## Development Setup

This project uses `uv` for Python package management with a virtual environment:

```bash
# Create venv (if doesn't exist)
uv venv

# Install dependencies (GPU version)
uv sync --extra gpu

# Or for CPU/MPS
uv sync --extra cpu

# Activate the environment
source .venv/bin/activate

# Build the Rust tokenizer (required)
uv run maturin develop --release --manifest-path rustbpe/Cargo.toml
```

The project requires Python >=3.10 and uses PyTorch with CUDA 12.8 (or CPU fallback).

## Running Commands

### Training Scripts

All training scripts support both single-GPU and multi-GPU (distributed) execution:

```bash
# Single GPU
python -m scripts.base_train

# Multi-GPU (8 GPUs)
torchrun --standalone --nproc_per_node=8 -m scripts.base_train

# With hyperparameter overrides
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth=26 --device_batch_size=16
```

### Main Training Pipeline

The complete pipeline is orchestrated by `speedrun.sh` (~$100, 4 hours on 8XH100):

1. **Tokenizer**: `python -m scripts.tok_train` → trains BPE tokenizer with vocab size 65536
2. **Base training (pretraining)**: `scripts.base_train` → trains Transformer on raw text
3. **Midtraining**: `scripts.mid_train` → teaches conversation format, tool use, multiple choice
4. **SFT (Supervised Fine-Tuning)**: `scripts.chat_sft` → domain adaptation
5. **RL (optional)**: `scripts.chat_rl` → reinforcement learning (currently GSM8K only)

### Evaluation

```bash
# Base model evaluation
torchrun --standalone --nproc_per_node=8 -m scripts.base_eval  # CORE score
torchrun --standalone --nproc_per_node=8 -m scripts.base_loss  # bits per byte

# Chat model evaluation
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i sft  # eval SFT checkpoint
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i mid  # eval midtraining
torchrun --standalone --nproc_per_node=8 -m scripts.chat_eval -- -i rl -a GSM8K  # eval RL on specific task
```

### Inference

```bash
# CLI chat
python -m scripts.chat_cli -p "Why is the sky blue?"  # single prompt
python -m scripts.chat_cli  # interactive mode

# Web UI (ChatGPT-like interface)
python -m scripts.chat_web
```

### Context Distillation

Bake conversation knowledge into model weights (no context needed at inference):

```bash
# Single GPU
python -m scripts.context_distill --context_file=examples/sample_conversation.jsonl

# Multi-GPU (8 GPUs)
torchrun --standalone --nproc_per_node=8 -m scripts.context_distill -- \
  --context_file=examples/sample_conversation.jsonl \
  --run=my_distill_run
```

See `docs/context_distillation.md` for detailed documentation.

### Testing

```bash
# Run tokenizer tests
python -m pytest tests/test_rustbpe.py -v -s

# Run specific test
python -m pytest tests/test_engine.py -v -s
```

## Architecture

### Core Components

- **`nanochat/gpt.py`**: Transformer model with rotary embeddings, QK norm, untied weights, ReLU² activation, Multi-Query Attention (MQA), and RMSNorm
- **`nanochat/engine.py`**: Efficient inference engine with KV caching
- **`nanochat/dataloader.py`**: Streaming tokenizing distributed data loader for pretraining
- **`nanochat/tokenizer.py`**: BPE tokenizer wrapper (uses custom Rust implementation)
- **`nanochat/muon.py`** / **`nanochat/adamw.py`**: Distributed optimizers (Muon for matrices, AdamW for embeddings)
- **`nanochat/configurator.py`**: Configuration system - scripts define hyperparameters as module-level variables, overridable via CLI (`--key=value`)
- **`nanochat/context_distillation.py`**: Context distillation implementation - question generation, teacher annotation, KL-based distillation losses

### Training Stages

1. **Base training**: Next-token prediction on raw text from FineWeb dataset
2. **Midtraining**: Continues pretraining with mixed data (text + conversations + tasks) to teach conversation format
3. **SFT**: Fine-tunes on high-quality conversations for instruction following
4. **RL**: Optional reinforcement learning stage (currently limited to GSM8K)
5. **Context Distillation**: Bakes specific conversation knowledge into model weights via teacher-student KL divergence (see `docs/context_distillation.md`)

### Task System

`tasks/` directory contains evaluation benchmarks:
- Each task inherits from `Task` base class (`tasks/common.py`)
- `eval_type` property defines evaluation mode: `'generative'` or `'categorical'`
- Tasks can be combined with `TaskMixture` (proportional sampling) or `TaskSequence` (sequential)
- Examples: ARC (science questions), GSM8K (math), HumanEval (coding), MMLU (multiple choice), SmolTalk (conversations)

### Data Management

- Pretraining data stored in parquet shards (~250M chars/shard, ~100MB compressed)
- Dataset downloaded via `python -m nanochat.dataset -n <num_shards>`
- Data streaming handles tokenization on-the-fly during training
- Default cache: `~/.cache/nanochat` (set via `NANOCHAT_BASE_DIR`)

### Custom Rust Tokenizer (rustbpe)

A minimal BPE tokenizer training implementation (tiktoken only does inference). Built with Maturin as a Python extension. The tokenizer exports vocab for inference compatibility with tiktoken.

## Hyperparameter Tuning

Key parameters when adapting runs:

- **`--depth`**: Number of Transformer layers (d20 = 20 layers = 561M params, d26 = 26 layers, d32 = 32 layers = 1.9B params)
- **`--device_batch_size`**: Per-GPU batch size - reduce if OOM (32→16→8→4→2→1)
- **`--max_seq_len`**: Context length (default 2048)
- **`--target_param_data_ratio`**: Data-to-param ratio for Chinchilla scaling (default 20)

The code automatically handles gradient accumulation to maintain effective batch size when reducing `device_batch_size`.

## Memory Management

If you encounter OOM errors:
1. Reduce `--device_batch_size` (the code auto-compensates with gradient accumulation)
2. For models larger than d20, you may need to halve batch size (e.g., d26 uses `--device_batch_size=16`)
3. The code supports running on A100 (80GB), H100, or smaller GPUs with appropriate tuning

## WandB Integration

Logging to Weights & Biases is optional:
- Run `wandb login` first
- Pass `--run=<run_name>` to training scripts
- Default `--run=dummy` skips WandB logging (local-only)
- In shell scripts: set `WANDB_RUN` environment variable

## Report Generation

Training runs generate a `report.md` with metrics and evaluations:
```bash
python -m nanochat.report reset     # Clear and initialize report
python -m nanochat.report generate  # Compile final report
```
