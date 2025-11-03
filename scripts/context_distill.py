"""
Context Distillation: Bake conversation context into model weights.

This script implements the formal method from plans/context_distillation_def.md.
It trains a student model to answer questions about a conversation WITHOUT having
access to that conversation at inference time, by distilling knowledge from a
teacher model that DOES have access to the conversation.

Run on one GPU:
    python -m scripts.context_distill --context_file=conversation.jsonl

Run distributed:
    torchrun --standalone --nproc_per_node=8 -m scripts.context_distill -- --context_file=conversation.jsonl
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import wandb
import torch
import torch.distributed as dist
from contextlib import nullcontext
from typing import List, Dict

from nanochat.common import compute_init, compute_cleanup, get_base_dir, print0, DummyWandb, autodetect_device_type
from nanochat.checkpoint_manager import load_model, save_checkpoint
from nanochat.engine import Engine
from nanochat.context_distillation import (
    generate_questions,
    filter_questions,
    collect_teacher_signals,
    compute_total_loss,
    categorize_questions_by_difficulty,
    evaluate_distilled_model,
)

# -----------------------------------------------------------------------------
# Hyperparameters
run = "dummy"  # wandb run name ("dummy" = no wandb logging)

# Input/Output
context_file = ""  # Path to conversation file (jsonl format, one message per line)
source = "sft"  # Which checkpoint to load as base (base|mid|sft)
model_tag = None  # Model tag to load
step = None  # Step to load
output_name = "distilled"  # Name for output checkpoint

# Question Generation (§2)
k_per_item = 3  # Questions per atomic item
max_questions = 1000  # Maximum total questions to generate
question_quality_threshold = 0.5  # Filter threshold for question quality

# Teacher Parameters (§3)
teacher_temperature = 1.5  # Temperature for soft targets (1.0-2.0)
max_answer_tokens = 256  # Max tokens for teacher answers

# Training (§4-5)
device_type = ""  # cuda|cpu|mps (empty => autodetect)
dtype = "bfloat16"
device_batch_size = 4  # Batch size per device
num_epochs = 3  # Number of passes over question set
target_examples_per_step = 32  # Total examples per optimization step

# Loss Weights (§4.4)
lambda_kl = 1.0  # Weight for KL divergence loss
lambda_ce = 0.5  # Weight for hard CE loss
temperature = 1.5  # Distillation temperature (matches teacher_temperature)

# Optimization
embedding_lr = 0.1  # Learning rate for embeddings (lower than normal)
unembedding_lr = 0.002  # Learning rate for unembedding
matrix_lr = 0.01  # Learning rate for matrices (lower than normal)
weight_decay = 0.0
init_lr_frac = 0.5  # Start at 50% of base LR

# Curriculum Learning (§5)
use_curriculum = True  # Whether to use phased training
phase_a_epochs = 1  # Recall phase
phase_b_epochs = 1  # Application phase
phase_c_epochs = 1  # Robustness phase

# Evaluation
eval_every = 50  # Evaluate every N steps
eval_questions_count = 100  # Number of questions for validation

# Anti-forgetting (§4.2)
lambda_reg = 0.0  # Regularization weight (0 = disabled for now)

# Configuration override
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open(os.path.join('nanochat', 'configurator.py')).read())
user_config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

# Validation
assert context_file, "Must provide --context_file with conversation to distill"
assert os.path.exists(context_file), f"Context file not found: {context_file}"

# Compute init
device_type = autodetect_device_type() if device_type == "" else device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
ptdtype = torch.float32 if dtype == 'float32' else torch.bfloat16
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()

# Wandb logging
use_dummy_wandb = run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(
    project="nanochat-context-distill",
    name=run,
    config=user_config,
    save_code=True
)

# -----------------------------------------------------------------------------
# Load conversation context
print0(f"Loading conversation from {context_file}")
conversation = []
with open(context_file, 'r') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        conversation.append(msg)

print0(f"Loaded {len(conversation)} messages")

# -----------------------------------------------------------------------------
# Load models
print0(f"Loading teacher model from {source}...")
teacher_model, tokenizer, meta = load_model(source, device, phase="eval", model_tag=model_tag, step=step)
teacher_model.eval()

print0(f"Loading student model from {source}...")
student_model, _, _ = load_model(source, device, phase="train", model_tag=model_tag, step=step)
orig_student_model = student_model  # Keep reference to uncompiled model

# Create engine for evaluation
engine = Engine(student_model, tokenizer)

# -----------------------------------------------------------------------------
# Question Generation (§2)
print0("Generating questions from conversation...")
raw_questions = generate_questions(
    conversation,
    k_per_item=k_per_item,
    enforce_coverage=True
)
print0(f"Generated {len(raw_questions)} raw questions")

# Filter questions
questions = filter_questions(
    raw_questions,
    conversation,
    min_quality_score=question_quality_threshold
)
print0(f"Filtered to {len(questions)} high-quality questions")

# Limit total questions
if len(questions) > max_questions:
    questions = questions[:max_questions]
    print0(f"Limited to {max_questions} questions")

if not questions:
    print0("ERROR: No questions generated. Check your conversation file.")
    exit(1)

# Split into train/eval
eval_split = min(eval_questions_count, len(questions) // 5)
eval_questions = questions[:eval_split]
train_questions = questions[eval_split:]
print0(f"Split: {len(train_questions)} train, {len(eval_questions)} eval")

# Categorize by difficulty for curriculum (§5)
if use_curriculum:
    from nanochat.context_distillation import parse_conversation_to_atomic_items
    items = parse_conversation_to_atomic_items(conversation)
    phased_questions = categorize_questions_by_difficulty(train_questions, items)
    print0(f"Curriculum phases: Recall={len(phased_questions['recall'])}, "
           f"Application={len(phased_questions['application'])}, "
           f"Robustness={len(phased_questions['robustness'])}")
else:
    phased_questions = {"all": train_questions}

# -----------------------------------------------------------------------------
# Collect Teacher Signals (§3)
print0("Collecting teacher signals...")
print0("(This may take a while for large question sets)")

all_train_signals = {}
for phase_name, phase_questions in phased_questions.items():
    if not phase_questions:
        continue

    print0(f"Collecting teacher signals for phase '{phase_name}' ({len(phase_questions)} questions)...")
    signals = collect_teacher_signals(
        phase_questions,
        conversation,
        teacher_model,
        tokenizer,
        device=device,
        temperature=teacher_temperature,
        max_new_tokens=max_answer_tokens
    )
    all_train_signals[phase_name] = signals
    print0(f"Collected {len(signals)} teacher signals for phase '{phase_name}'")

# Collect eval signals
print0(f"Collecting teacher signals for evaluation ({len(eval_questions)} questions)...")
eval_signals = collect_teacher_signals(
    eval_questions,
    conversation,
    teacher_model,
    tokenizer,
    device=device,
    temperature=teacher_temperature,
    max_new_tokens=max_answer_tokens
)
print0(f"Collected {len(eval_signals)} evaluation signals")

# -----------------------------------------------------------------------------
# Data loader
def distillation_data_generator(signals, batch_size, tokenizer, device):
    """
    Generator that yields batches of (question, teacher_logits, teacher_tokens, weight).
    """
    pad_token_id = tokenizer.encode_special("<|assistant_end|>")
    batch = []

    while True:
        for signal in signals:
            # Prepare question as input
            q_messages = [{"role": "user", "content": signal.question}]
            q_ids, _ = tokenizer.render_conversation(q_messages)

            # Teacher logits and tokens
            teacher_logits = signal.token_logits.to(device)
            teacher_tokens = signal.token_ids.to(device)
            weight = signal.weight

            batch.append((q_ids, teacher_logits, teacher_tokens, weight))

            if len(batch) == batch_size:
                yield collate_batch(batch, pad_token_id, device)
                batch = []

def collate_batch(batch, pad_token_id, device):
    """Collate a batch of examples."""
    # Find max lengths
    max_prompt_len = max(len(q_ids) for q_ids, _, _, _ in batch)
    max_target_len = max(tgt.shape[0] for _, _, tgt, _ in batch)

    batch_size = len(batch)

    # Initialize tensors
    prompts = torch.full((batch_size, max_prompt_len), pad_token_id, dtype=torch.long, device=device)
    teacher_logits_batch = torch.zeros((batch_size, max_target_len, batch[0][1].shape[1]), device=device)
    teacher_tokens_batch = torch.full((batch_size, max_target_len), -1, dtype=torch.long, device=device)
    weights = torch.zeros(batch_size, device=device)

    for i, (q_ids, t_logits, t_tokens, weight) in enumerate(batch):
        prompt_len = len(q_ids)
        target_len = t_logits.shape[0]

        prompts[i, :prompt_len] = torch.tensor(q_ids, dtype=torch.long, device=device)
        teacher_logits_batch[i, :target_len] = t_logits
        teacher_tokens_batch[i, :target_len] = t_tokens
        weights[i] = weight

    return prompts, teacher_logits_batch, teacher_tokens_batch, weights

# -----------------------------------------------------------------------------
# Optimizer setup
optimizers = student_model.setup_optimizers(
    unembedding_lr=unembedding_lr,
    embedding_lr=embedding_lr,
    matrix_lr=matrix_lr,
    weight_decay=weight_decay,
)

for opt in optimizers:
    for group in opt.param_groups:
        group["lr"] = group["lr"] * init_lr_frac
        group["initial_lr"] = group["lr"]

# -----------------------------------------------------------------------------
# Training loop (§5)

examples_per_step = device_batch_size * ddp_world_size
assert target_examples_per_step % examples_per_step == 0
grad_accum_steps = target_examples_per_step // examples_per_step
print0(f"Gradient accumulation steps: {grad_accum_steps}")

# Determine training schedule
if use_curriculum:
    training_schedule = [
        ("recall", phase_a_epochs),
        ("application", phase_b_epochs),
        ("robustness", phase_c_epochs),
    ]
else:
    training_schedule = [("all", num_epochs)]

# Learning rate scheduler
def get_lr_multiplier(phase_progress):
    """Linear decay within each phase."""
    return 1.0 - phase_progress

# Training state
global_step = 0
best_eval_loss = float('inf')

print0("Starting training...")

for phase_name, phase_epochs in training_schedule:
    if phase_name not in all_train_signals:
        print0(f"Skipping phase '{phase_name}' (no questions)")
        continue

    signals = all_train_signals[phase_name]
    if not signals:
        continue

    print0(f"\n{'='*60}")
    print0(f"Phase: {phase_name} ({phase_epochs} epochs, {len(signals)} questions)")
    print0(f"{'='*60}")

    num_iterations = (len(signals) // target_examples_per_step) * phase_epochs
    if num_iterations == 0:
        num_iterations = phase_epochs  # At least run for the specified epochs

    data_loader = distillation_data_generator(signals, device_batch_size, tokenizer, device)

    for phase_step in range(num_iterations):
        last_step = phase_step == num_iterations - 1

        # Evaluation
        if last_step or phase_step % eval_every == 0:
            student_model.eval()

            # Compute validation loss
            eval_losses = []
            eval_loader = distillation_data_generator(eval_signals, device_batch_size, tokenizer, device)

            with torch.no_grad(), autocast_ctx:
                for _ in range(min(10, len(eval_signals) // device_batch_size + 1)):
                    prompts, t_logits, t_tokens, weights = next(eval_loader)

                    # Get student logits
                    s_logits = student_model(prompts)  # [B, T, V]

                    # Compute loss for each example
                    for b in range(prompts.shape[0]):
                        s_log = s_logits[b]
                        t_log = t_logits[b]
                        t_tok = t_tokens[b]
                        w = weights[b].item()

                        # Only compute loss on valid positions (not padding)
                        valid_mask = t_tok >= 0
                        if valid_mask.sum() == 0:
                            continue

                        s_log_valid = s_log[valid_mask]
                        t_log_valid = t_log[valid_mask]
                        t_tok_valid = t_tok[valid_mask]

                        loss, _ = compute_total_loss(
                            s_log_valid, t_log_valid, t_tok_valid,
                            weight=w, temperature=temperature,
                            lambda_ce=lambda_ce, lambda_kl=lambda_kl
                        )
                        eval_losses.append(loss)

            if eval_losses:
                eval_loss = torch.stack(eval_losses).mean()
                if ddp:
                    dist.all_reduce(eval_loss, op=dist.ReduceOp.AVG)
                eval_loss = eval_loss.item()
            else:
                eval_loss = 0.0

            print0(f"Phase {phase_name} Step {phase_step:04d}/{num_iterations:04d} | "
                   f"Eval loss: {eval_loss:.6f}")

            wandb_run.log({
                "global_step": global_step,
                "phase": phase_name,
                "eval_loss": eval_loss,
            })

            if eval_loss < best_eval_loss:
                best_eval_loss = eval_loss

            student_model.train()

        if last_step:
            break

        # Training step
        total_loss = 0.0
        loss_components = {"kl": 0.0, "ce": 0.0, "weight": 0.0}

        for micro_step in range(grad_accum_steps):
            prompts, t_logits, t_tokens, weights = next(data_loader)

            with autocast_ctx:
                # Get student logits
                s_logits = student_model(prompts)  # [B, T, V]

                # Compute loss for each example in batch
                batch_loss = 0.0
                for b in range(prompts.shape[0]):
                    s_log = s_logits[b]
                    t_log = t_logits[b]
                    t_tok = t_tokens[b]
                    w = weights[b].item()

                    # Only compute loss on valid positions
                    valid_mask = t_tok >= 0
                    if valid_mask.sum() == 0:
                        continue

                    s_log_valid = s_log[valid_mask]
                    t_log_valid = t_log[valid_mask]
                    t_tok_valid = t_tok[valid_mask]

                    loss, components = compute_total_loss(
                        s_log_valid, t_log_valid, t_tok_valid,
                        weight=w, temperature=temperature,
                        lambda_ce=lambda_ce, lambda_kl=lambda_kl
                    )
                    batch_loss += loss

                    # Track components
                    for k, v in components.items():
                        loss_components[k] += v

                # Average over batch and accumulation
                batch_loss = batch_loss / (prompts.shape[0] * grad_accum_steps)

            batch_loss.backward()
            total_loss += batch_loss.detach()

        # Update learning rate
        phase_progress = phase_step / num_iterations
        lrm = get_lr_multiplier(phase_progress)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lrm

        # Optimizer step
        for opt in optimizers:
            opt.step()
        student_model.zero_grad(set_to_none=True)

        # Logging
        if phase_step % 10 == 0 or last_step:
            avg_components = {k: v / grad_accum_steps / device_batch_size for k, v in loss_components.items()}
            print0(f"Phase {phase_name} Step {phase_step:04d}/{num_iterations:04d} | "
                   f"Loss: {total_loss.item():.6f} | "
                   f"KL: {avg_components['kl']:.6f} | "
                   f"CE: {avg_components['ce']:.6f} | "
                   f"LRM: {lrm:.4f}")

            wandb_run.log({
                "global_step": global_step,
                "phase": phase_name,
                "train_loss": total_loss.item(),
                "kl_loss": avg_components['kl'],
                "ce_loss": avg_components['ce'],
                "lr_multiplier": lrm,
            })

        global_step += 1

# -----------------------------------------------------------------------------
# Final evaluation
print0("\nRunning final evaluation...")
student_model.eval()
with torch.no_grad():
    metrics = evaluate_distilled_model(
        student_model,
        teacher_model,
        tokenizer,
        eval_questions,
        conversation,
        device=device
    )

print0(f"Final metrics:")
for k, v in metrics.items():
    print0(f"  {k}: {v:.4f}")

# -----------------------------------------------------------------------------
# Save checkpoint
if master_process:
    base_dir = get_base_dir()
    depth = student_model.config.n_layer
    model_tag_out = f"d{depth}"
    checkpoint_dir = os.path.join(base_dir, "context_distill_checkpoints", model_tag_out, output_name)

    save_checkpoint(
        checkpoint_dir,
        global_step,
        orig_student_model.state_dict(),
        None,  # Don't save optimizer state
        {
            "global_step": global_step,
            "eval_loss": best_eval_loss,
            "metrics": metrics,
            "model_config": student_model.config.__dict__,
            "user_config": user_config,
            "context_file": context_file,
            "num_questions": len(questions),
        }
    )
    print0(f"✅ Saved distilled model to {checkpoint_dir}")

# Log to report
from nanochat.report import get_report
get_report().log(section="Context Distillation", data=[
    user_config,
    {
        "Context file": context_file,
        "Total questions": len(questions),
        "Training questions": len(train_questions),
        "Eval questions": len(eval_questions),
        "Training steps": global_step,
        "Best eval loss": best_eval_loss,
        **metrics,
    }
])

# Cleanup
wandb_run.finish()
compute_cleanup()
print0("✅ Context distillation complete!")
