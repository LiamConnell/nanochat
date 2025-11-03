# Context Distillation

Context distillation allows you to "bake" knowledge from a specific conversation into a model's weights, so the model can answer questions about that conversation without needing the conversation as context at inference time.

## Overview

This implementation follows the formal method described in `plans/context_distillation_def.md`:

1. **Question Generation** - Parse the conversation into atomic facts and generate diverse questions covering the content
2. **Teacher Annotation** - Run a teacher model with conversation access to get soft probability distributions
3. **Student Training** - Train a student model to match the teacher's outputs WITHOUT conversation access
4. **Evaluation** - Verify the student can answer questions about the conversation from memory

## Quick Start

### 1. Prepare Your Conversation

Create a conversation file in JSONL format (one message per line):

```jsonl
{"role": "system", "content": "You are a helpful assistant."}
{"role": "user", "content": "What is quantum computing?"}
{"role": "assistant", "content": "Quantum computing uses quantum mechanics..."}
```

See `examples/sample_conversation.jsonl` for a complete example.

### 2. Run Context Distillation

Single GPU:
```bash
python -m scripts.context_distill --context_file=examples/sample_conversation.jsonl
```

Multi-GPU (8 GPUs):
```bash
torchrun --standalone --nproc_per_node=8 -m scripts.context_distill -- \
  --context_file=examples/sample_conversation.jsonl \
  --run=my_distill_run
```

### 3. Test the Distilled Model

The model will be saved to `~/.cache/nanochat/context_distill_checkpoints/`. You can test it:

```python
from nanochat.checkpoint_manager import load_model
from nanochat.engine import Engine

model, tokenizer, meta = load_model("context_distill", device="cuda")
engine = Engine(model, tokenizer)

# Ask a question about the conversation (without providing the conversation!)
response = engine.generate([
    {"role": "user", "content": "What did we discuss about transformers?"}
])
print(response)
```

## Key Hyperparameters

### Question Generation
- `--k_per_item=3` - Questions per atomic fact (increase for more coverage)
- `--max_questions=1000` - Maximum total questions to generate
- `--question_quality_threshold=0.5` - Filter threshold for question quality

### Teacher Configuration
- `--teacher_temperature=1.5` - Temperature for soft targets (1.0-2.0)
- `--max_answer_tokens=256` - Max tokens for teacher responses

### Training
- `--num_epochs=3` - Training epochs over the question set
- `--device_batch_size=4` - Batch size per GPU
- `--target_examples_per_step=32` - Total examples per optimization step

### Loss Weights
- `--lambda_kl=1.0` - Weight for KL divergence (soft targets)
- `--lambda_ce=0.5` - Weight for cross-entropy (hard targets)
- `--temperature=1.5` - Distillation temperature

### Learning Rates
- `--embedding_lr=0.1` - LR for embeddings (lower than standard training)
- `--unembedding_lr=0.002` - LR for output layer
- `--matrix_lr=0.01` - LR for weight matrices

### Curriculum Learning
- `--use_curriculum=True` - Enable phased training
- `--phase_a_epochs=1` - Recall phase (extractive questions)
- `--phase_b_epochs=1` - Application phase (how/why questions)
- `--phase_c_epochs=1` - Robustness phase (counterfactuals)

## Advanced Usage

### Custom Question Generation

You can provide your own questions instead of auto-generating them:

```python
# Create a file with one question per line
with open('my_questions.txt', 'w') as f:
    f.write("What is the main topic discussed?\\n")
    f.write("Who are the key people mentioned?\\n")
    f.write("What are the three main points?\\n")
```

Then modify the script to load these questions.

### Multi-Conversation Distillation

To distill multiple conversations:

```bash
# Distill first conversation
python -m scripts.context_distill --context_file=conv1.jsonl --output_name=conv1

# Continue from first distillation for second conversation
python -m scripts.context_distill --context_file=conv2.jsonl --output_name=conv2 \
  --source=context_distill --model_tag=d20 --step=<step_from_conv1>
```

### Fine-tuning Learning Rates

If the model overfits or underfits:

- **Overfitting**: Reduce `--init_lr_frac` (try 0.3 or 0.1), increase regularization
- **Underfitting**: Increase `--num_epochs`, increase `--k_per_item` for more questions
- **Forgetting base knowledge**: Increase `--lambda_reg` (anti-forgetting regularization)

## Implementation Details

### Question Generation (§2)

The script:
1. Parses conversation into atomic items (facts, claims, definitions)
2. Builds a content graph connecting items to question templates
3. Generates questions ensuring coverage (each item in ≥k questions)
4. Filters low-quality questions based on fluency and specificity

### Teacher Annotation (§3)

For each question:
1. Provide conversation as context to teacher model
2. Generate answer and extract token-level logits
3. Compute confidence (entropy-based weighting)
4. Store soft distributions for distillation

### Distillation Loss (§4)

The training objective combines:
- **KL divergence**: Match teacher's soft probability distributions
- **Cross-entropy**: Match teacher's actual tokens (hard targets)
- **Example weighting**: Down-weight low-confidence teacher answers

```
L = E[w(q) * (λ_kl * L_kl + λ_ce * L_ce)]
```

### Curriculum Learning (§5)

Three-phase training:
1. **Phase A (Recall)**: Short, extractive questions
2. **Phase B (Application)**: How/why questions
3. **Phase C (Robustness)**: Counterfactual questions

Each phase trains on progressively harder questions.

## Evaluation

The script evaluates:
- **Exact match**: Student answer = teacher answer
- **F1 score**: Token-level overlap between answers
- **KL divergence**: Distribution similarity

## Tips

1. **Start small**: Test with a short conversation first
2. **Monitor eval loss**: Should decrease steadily; plateau = increase questions or epochs
3. **Check question quality**: Inspect generated questions; filter threshold may need tuning
4. **GPU memory**: Reduce `--device_batch_size` or `--max_answer_tokens` if OOM
5. **Curriculum helps**: Phased training usually improves final performance

## Limitations

1. **Question generation**: Current implementation uses simple heuristics; using an LLM would generate better questions
2. **No retrieval fallback**: Student has no way to decline if it doesn't know
3. **Inference cost**: Collecting teacher signals can be slow for large question sets
4. **Forgetting**: May degrade performance on unrelated tasks (use regularization)

## Citation

Based on the formal method: *Context Distillation via Self-Questioning Teacher-Student KL*

See `plans/context_distillation_def.md` for the complete mathematical specification.
