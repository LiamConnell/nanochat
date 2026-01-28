"""
Knowledge Retention Score (KRS) Evaluation Framework for Contextual Distillation.

This module provides evaluation metrics for measuring how well knowledge has been
internalized into a model through contextual distillation training. It supports:

1. Knowledge Retention Score (KRS) - Closed-book QA accuracy on trained documents
2. Forgetting Ratio - Track capability loss on unrelated benchmarks
3. Multiple scoring metrics: exact match, token F1, semantic similarity

Example usage:
    from tasks.krs_eval import KRSEval, compute_krs, compute_forgetting_ratio

    # Load held-out questions
    krs_task = KRSEval(filepath="data/krs_test.jsonl")

    # Compute KRS
    metrics = compute_krs(model, tokenizer, engine, krs_task)
    print(f"KRS: {metrics['krs']:.2%}")
    print(f"Exact Match: {metrics['exact_match']:.2%}")
    print(f"Token F1: {metrics['token_f1']:.2%}")

    # Compute forgetting ratio
    forgetting = compute_forgetting_ratio(
        current_metrics={'mmlu': 0.72, 'arc': 0.68},
        baseline_metrics={'mmlu': 0.75, 'arc': 0.70}
    )
"""

import json
import os
import re
import string
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

from tasks.common import Task


# =============================================================================
# Scoring Functions
# =============================================================================

def normalize_answer(s: str) -> str:
    """
    Normalize answer text for comparison.
    Lowercases, removes articles, punctuation, and extra whitespace.
    Following SQuAD evaluation conventions.
    """
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def remove_punctuation(text):
        return ''.join(c for c in text if c not in string.punctuation)

    def remove_extra_whitespace(text):
        return ' '.join(text.split())

    s = s.lower()
    s = remove_articles(s)
    s = remove_punctuation(s)
    s = remove_extra_whitespace(s)
    return s


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """
    Compute exact match (EM) score after normalization.
    Returns 1.0 if prediction matches ground truth exactly, 0.0 otherwise.
    """
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def token_f1_score(prediction: str, ground_truth: str) -> float:
    """
    Compute token-level F1 score between prediction and ground truth.
    Following SQuAD evaluation methodology.

    Returns F1 score between 0.0 and 1.0.
    """
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        # Edge case: empty predictions or ground truth
        return float(pred_tokens == gt_tokens)

    # Count token occurrences
    pred_counter = Counter(pred_tokens)
    gt_counter = Counter(gt_tokens)

    # Compute overlap
    common = pred_counter & gt_counter
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    f1 = (2 * precision * recall) / (precision + recall)

    return f1


def semantic_similarity_score(
    prediction: str,
    ground_truth: str,
    embedding_model: str = "text-embedding-004"
) -> float:
    """
    Compute semantic similarity using embeddings (optional, requires google-genai).
    Uses cosine similarity between embedding vectors.

    Args:
        prediction: The model's predicted answer
        ground_truth: The expected answer
        embedding_model: The embedding model to use

    Returns:
        Cosine similarity score between 0.0 and 1.0.
        Returns 0.0 if embeddings cannot be computed.
    """
    try:
        from google import genai
        import numpy as np

        client = genai.Client()

        # Get embeddings for both texts
        result = client.models.embed_content(
            model=embedding_model,
            contents=[prediction, ground_truth],
        )

        pred_embedding = np.array(result.embeddings[0].values)
        gt_embedding = np.array(result.embeddings[1].values)

        # Compute cosine similarity
        cosine_sim = np.dot(pred_embedding, gt_embedding) / (
            np.linalg.norm(pred_embedding) * np.linalg.norm(gt_embedding)
        )

        # Normalize to [0, 1] range (cosine can be negative)
        return float(max(0.0, cosine_sim))

    except Exception as e:
        # Silently fail and return 0 if embeddings unavailable
        # This allows evaluation to proceed without semantic similarity
        return 0.0


@dataclass
class KRSMetrics:
    """Container for KRS evaluation metrics."""
    exact_match: float
    token_f1: float
    semantic_similarity: float
    krs: float  # Combined score
    num_evaluated: int

    def to_dict(self) -> dict:
        return {
            'exact_match': self.exact_match,
            'token_f1': self.token_f1,
            'semantic_similarity': self.semantic_similarity,
            'krs': self.krs,
            'num_evaluated': self.num_evaluated,
        }


# =============================================================================
# KRS Evaluation Task
# =============================================================================

class KRSEval(Task):
    """
    Task for evaluating Knowledge Retention Score (KRS).

    Loads QA pairs from a JSONL file where each line contains:
    {
        "messages": [
            {"role": "user", "content": "question text"},
            {"role": "assistant", "content": "expected answer"}
        ],
        "metadata": {
            "source_document": "doc_id",
            "question_type": "factual|reasoning|synthesis",
            "difficulty": "easy|medium|hard"
        }
    }

    The evaluation is generative - we sample from the model and compare
    against the ground truth answer using multiple metrics.
    """

    def __init__(
        self,
        filepath: str,
        difficulty_filter: Optional[str] = None,
        question_type_filter: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize KRS evaluation task.

        Args:
            filepath: Path to JSONL file with QA pairs
            difficulty_filter: Filter to specific difficulty (easy|medium|hard)
            question_type_filter: Filter to specific type (factual|reasoning|synthesis)
        """
        super().__init__(**kwargs)
        self.filepath = filepath
        self.difficulty_filter = difficulty_filter
        self.question_type_filter = question_type_filter
        self.examples = []

        if not os.path.exists(filepath):
            print(f"Warning: KRS evaluation file {filepath} does not exist")
            return

        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"Warning: Invalid JSON at line {line_num}: {e}")
                    continue

                # Support both formats: with and without 'messages' wrapper
                if 'messages' in data:
                    messages = data['messages']
                    metadata = data.get('metadata', {})
                elif isinstance(data, list):
                    # Legacy format: just a list of messages
                    messages = data
                    metadata = {}
                else:
                    print(f"Warning: Invalid format at line {line_num}")
                    continue

                # Validate message structure
                if len(messages) < 2:
                    print(f"Warning: Need at least 2 messages at line {line_num}")
                    continue

                if messages[0].get('role') != 'user' or messages[-1].get('role') != 'assistant':
                    print(f"Warning: Invalid role structure at line {line_num}")
                    continue

                # Apply filters
                if self.difficulty_filter and metadata.get('difficulty') != self.difficulty_filter:
                    continue
                if self.question_type_filter and metadata.get('question_type') != self.question_type_filter:
                    continue

                self.examples.append({
                    'messages': messages,
                    'metadata': metadata,
                })

        print(f"Loaded {len(self.examples)} KRS evaluation examples from {filepath}")

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return len(self.examples)

    def get_example(self, index):
        return self.examples[index]

    def evaluate(self, conversation: dict, completion: str) -> dict:
        """
        Evaluate a single prediction against ground truth.

        Args:
            conversation: The conversation dict with messages
            completion: The model's generated response

        Returns:
            Dict with exact_match, token_f1, and semantic_similarity scores
        """
        # Extract ground truth from last assistant message
        ground_truth = conversation['messages'][-1]['content']
        if isinstance(ground_truth, list):
            # Handle multi-part content (e.g., from GSM8K-style tasks)
            ground_truth = ''.join(
                part.get('text', '') for part in ground_truth
                if isinstance(part, dict)
            )

        # Compute all metrics
        em = exact_match_score(completion, ground_truth)
        f1 = token_f1_score(completion, ground_truth)

        return {
            'exact_match': em,
            'token_f1': f1,
            'ground_truth': ground_truth,
            'prediction': completion,
        }


# =============================================================================
# Main Evaluation Functions
# =============================================================================

def compute_krs(
    model,
    tokenizer,
    engine,
    krs_task: KRSEval,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50,
    max_problems: Optional[int] = None,
    use_semantic_similarity: bool = False,
    verbose: bool = True,
) -> KRSMetrics:
    """
    Compute Knowledge Retention Score for a model on closed-book QA.

    This measures how well the model has internalized knowledge from
    training documents by testing it on held-out questions without
    providing any context.

    Args:
        model: The nanochat model to evaluate
        tokenizer: The tokenizer for the model
        engine: The Engine instance for generation
        krs_task: KRSEval task with test questions
        max_new_tokens: Maximum tokens to generate per response
        temperature: Sampling temperature (0.0 = greedy)
        top_k: Top-k sampling parameter
        max_problems: Maximum number of problems to evaluate (None = all)
        use_semantic_similarity: Whether to compute semantic similarity (slower)
        verbose: Whether to print progress

    Returns:
        KRSMetrics with all scores and combined KRS
    """
    from nanochat.common import get_dist_info

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()

    num_problems = len(krs_task) if max_problems is None else min(len(krs_task), max_problems)

    # Accumulators for metrics
    total_em = 0.0
    total_f1 = 0.0
    total_sem = 0.0
    num_evaluated = 0

    for i in range(ddp_rank, num_problems, ddp_world_size):
        conversation = krs_task[i]

        # Build prompt without the assistant response (closed-book)
        # We need only the user message(s), not the ground truth answer
        prompt_messages = [msg for msg in conversation['messages'] if msg['role'] == 'user']
        prompt_conversation = {'messages': prompt_messages}

        # Tokenize and generate
        encoded_prompt = tokenizer.render_for_completion(prompt_conversation)
        results, _ = engine.generate_batch(
            encoded_prompt,
            num_samples=1,
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

        # Decode completion
        prefix_length = len(encoded_prompt)
        completion = tokenizer.decode(results[0][prefix_length:])

        # Evaluate
        scores = krs_task.evaluate(conversation, completion)

        total_em += scores['exact_match']
        total_f1 += scores['token_f1']

        # Semantic similarity is optional (slow)
        if use_semantic_similarity:
            sem_score = semantic_similarity_score(
                scores['prediction'],
                scores['ground_truth']
            )
            total_sem += sem_score

        num_evaluated += 1

        if verbose:
            print(f"\r\033[KRank {ddp_rank} | Evaluated {num_evaluated} | "
                  f"EM: {total_em/num_evaluated:.2%} | F1: {total_f1/num_evaluated:.2%}",
                  end='', flush=True)

    if verbose:
        print()  # Newline after progress

    # Aggregate across all ranks
    if ddp:
        metrics_tensor = torch.tensor(
            [total_em, total_f1, total_sem, num_evaluated],
            dtype=torch.float64,
            device=device
        )
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
        total_em, total_f1, total_sem, num_evaluated = metrics_tensor.tolist()
        num_evaluated = int(num_evaluated)

    if num_evaluated == 0:
        return KRSMetrics(
            exact_match=0.0,
            token_f1=0.0,
            semantic_similarity=0.0,
            krs=0.0,
            num_evaluated=0,
        )

    # Compute averages
    avg_em = total_em / num_evaluated
    avg_f1 = total_f1 / num_evaluated
    avg_sem = total_sem / num_evaluated if use_semantic_similarity else 0.0

    # Combined KRS score
    # Weighted average: EM contributes most, then F1, then semantic
    if use_semantic_similarity:
        krs = (avg_em + avg_f1 + avg_sem) / 3.0
    else:
        krs = (avg_em + avg_f1) / 2.0

    return KRSMetrics(
        exact_match=avg_em,
        token_f1=avg_f1,
        semantic_similarity=avg_sem,
        krs=krs,
        num_evaluated=num_evaluated,
    )


def compute_forgetting_ratio(
    current_metrics: dict,
    baseline_metrics: dict,
) -> dict:
    """
    Compute forgetting ratio for each benchmark.

    Measures how much capability was lost on unrelated benchmarks
    after contextual distillation training.

    Forgetting Ratio = (baseline - current) / baseline
    - 0.0 = no forgetting (maintained performance)
    - Positive = performance degradation (forgetting)
    - Negative = performance improvement (unlikely but possible)

    Args:
        current_metrics: Dict of benchmark_name -> accuracy after training
        baseline_metrics: Dict of benchmark_name -> accuracy before training

    Returns:
        Dict with forgetting ratio for each benchmark and 'mean_forgetting'

    Example:
        >>> current = {'mmlu': 0.72, 'arc': 0.68, 'gsm8k': 0.45}
        >>> baseline = {'mmlu': 0.75, 'arc': 0.70, 'gsm8k': 0.50}
        >>> ratios = compute_forgetting_ratio(current, baseline)
        >>> print(ratios)
        {'mmlu': 0.04, 'arc': 0.029, 'gsm8k': 0.10, 'mean_forgetting': 0.056}
    """
    forgetting_ratios = {}

    for benchmark, baseline in baseline_metrics.items():
        if benchmark not in current_metrics:
            continue

        current = current_metrics[benchmark]

        if baseline == 0:
            # Avoid division by zero
            forgetting_ratios[benchmark] = 0.0
        else:
            forgetting_ratio = (baseline - current) / baseline
            forgetting_ratios[benchmark] = forgetting_ratio

    # Compute mean forgetting across all benchmarks
    if forgetting_ratios:
        mean_forgetting = sum(forgetting_ratios.values()) / len(forgetting_ratios)
        forgetting_ratios['mean_forgetting'] = mean_forgetting
    else:
        forgetting_ratios['mean_forgetting'] = 0.0

    return forgetting_ratios


def run_krs_eval(
    model,
    tokenizer,
    engine,
    filepath: str,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50,
    max_problems: Optional[int] = None,
    difficulty_filter: Optional[str] = None,
    question_type_filter: Optional[str] = None,
    use_semantic_similarity: bool = False,
    verbose: bool = True,
) -> dict:
    """
    High-level function to run KRS evaluation, matching chat_eval.py patterns.

    Args:
        model: The nanochat model
        tokenizer: The tokenizer
        engine: The generation Engine
        filepath: Path to JSONL with test questions
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        max_problems: Limit number of problems
        difficulty_filter: Filter by difficulty level
        question_type_filter: Filter by question type
        use_semantic_similarity: Compute semantic similarity scores
        verbose: Print progress

    Returns:
        Dict with all metrics
    """
    from nanochat.common import print0

    # Create the evaluation task
    krs_task = KRSEval(
        filepath=filepath,
        difficulty_filter=difficulty_filter,
        question_type_filter=question_type_filter,
    )

    if len(krs_task) == 0:
        print0("Warning: No KRS evaluation examples loaded")
        return {'krs': 0.0, 'exact_match': 0.0, 'token_f1': 0.0}

    # Run evaluation
    metrics = compute_krs(
        model=model,
        tokenizer=tokenizer,
        engine=engine,
        krs_task=krs_task,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        max_problems=max_problems,
        use_semantic_similarity=use_semantic_similarity,
        verbose=verbose,
    )

    # Print summary
    print0("=" * 50)
    print0(f"KRS Evaluation Results ({metrics.num_evaluated} questions)")
    print0(f"  Exact Match: {metrics.exact_match:.2%}")
    print0(f"  Token F1:    {metrics.token_f1:.2%}")
    if use_semantic_similarity:
        print0(f"  Semantic:    {metrics.semantic_similarity:.2%}")
    print0(f"  KRS (combined): {metrics.krs:.2%}")
    print0("=" * 50)

    return metrics.to_dict()


# =============================================================================
# Batch Evaluation Support
# =============================================================================

def batch_compute_krs(
    model,
    tokenizer,
    engine,
    krs_task: KRSEval,
    batch_size: int = 8,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50,
    max_problems: Optional[int] = None,
    verbose: bool = True,
) -> KRSMetrics:
    """
    Batch-optimized KRS computation for faster evaluation.

    Note: This is a simplified version that processes multiple prompts
    in batches for efficiency. It does not support semantic similarity
    to keep batch processing fast.

    Args:
        model: The nanochat model
        tokenizer: The tokenizer
        engine: The generation Engine
        krs_task: KRSEval task with test questions
        batch_size: Number of examples per batch
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        max_problems: Limit number of problems
        verbose: Print progress

    Returns:
        KRSMetrics with evaluation results
    """
    from nanochat.common import get_dist_info, print0

    ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
    device = model.get_device()

    num_problems = len(krs_task) if max_problems is None else min(len(krs_task), max_problems)

    # Collect all prompts for this rank
    problems_for_rank = list(range(ddp_rank, num_problems, ddp_world_size))

    total_em = 0.0
    total_f1 = 0.0
    num_evaluated = 0

    # Process in batches
    for batch_start in range(0, len(problems_for_rank), batch_size):
        batch_indices = problems_for_rank[batch_start:batch_start + batch_size]
        batch_conversations = [krs_task[i] for i in batch_indices]

        # Generate for each in batch (engine.generate_batch handles one prompt at a time)
        for conversation in batch_conversations:
            prompt_messages = [msg for msg in conversation['messages'] if msg['role'] == 'user']
            prompt_conversation = {'messages': prompt_messages}

            encoded_prompt = tokenizer.render_for_completion(prompt_conversation)
            results, _ = engine.generate_batch(
                encoded_prompt,
                num_samples=1,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )

            prefix_length = len(encoded_prompt)
            completion = tokenizer.decode(results[0][prefix_length:])

            scores = krs_task.evaluate(conversation, completion)
            total_em += scores['exact_match']
            total_f1 += scores['token_f1']
            num_evaluated += 1

        if verbose:
            print(f"\r\033[KRank {ddp_rank} | Batch {batch_start//batch_size + 1} | "
                  f"Evaluated {num_evaluated} | EM: {total_em/num_evaluated:.2%}",
                  end='', flush=True)

    if verbose:
        print()

    # Aggregate across ranks
    if ddp:
        metrics_tensor = torch.tensor(
            [total_em, total_f1, num_evaluated],
            dtype=torch.float64,
            device=device
        )
        dist.all_reduce(metrics_tensor, op=dist.ReduceOp.SUM)
        total_em, total_f1, num_evaluated = metrics_tensor.tolist()
        num_evaluated = int(num_evaluated)

    if num_evaluated == 0:
        return KRSMetrics(
            exact_match=0.0,
            token_f1=0.0,
            semantic_similarity=0.0,
            krs=0.0,
            num_evaluated=0,
        )

    avg_em = total_em / num_evaluated
    avg_f1 = total_f1 / num_evaluated
    krs = (avg_em + avg_f1) / 2.0

    print0(f"Final: EM={avg_em:.2%}, F1={avg_f1:.2%}, KRS={krs:.2%}")

    return KRSMetrics(
        exact_match=avg_em,
        token_f1=avg_f1,
        semantic_similarity=0.0,
        krs=krs,
        num_evaluated=num_evaluated,
    )


# =============================================================================
# Stratified Evaluation by Metadata
# =============================================================================

def compute_krs_by_strata(
    model,
    tokenizer,
    engine,
    filepath: str,
    stratify_by: str = 'difficulty',
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    top_k: int = 50,
    max_per_stratum: Optional[int] = None,
    verbose: bool = True,
) -> dict:
    """
    Compute KRS metrics stratified by a metadata field.

    This allows analyzing performance across different question types
    or difficulty levels to understand where the model succeeds or struggles.

    Args:
        model: The nanochat model
        tokenizer: The tokenizer
        engine: The generation Engine
        filepath: Path to JSONL with test questions
        stratify_by: Metadata field to stratify by ('difficulty' or 'question_type')
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        max_per_stratum: Max problems per stratum
        verbose: Print progress

    Returns:
        Dict with metrics for each stratum and overall

    Example output:
        {
            'easy': {'krs': 0.85, 'exact_match': 0.82, ...},
            'medium': {'krs': 0.72, 'exact_match': 0.68, ...},
            'hard': {'krs': 0.58, 'exact_match': 0.52, ...},
            'overall': {'krs': 0.72, 'exact_match': 0.67, ...}
        }
    """
    from nanochat.common import print0

    # Determine strata values
    strata_values = {
        'difficulty': ['easy', 'medium', 'hard'],
        'question_type': ['factual', 'reasoning', 'synthesis'],
    }

    if stratify_by not in strata_values:
        raise ValueError(f"stratify_by must be one of {list(strata_values.keys())}")

    results = {}

    for stratum in strata_values[stratify_by]:
        if verbose:
            print0(f"\nEvaluating stratum: {stratify_by}={stratum}")

        # Create filtered task
        if stratify_by == 'difficulty':
            krs_task = KRSEval(filepath=filepath, difficulty_filter=stratum)
        else:
            krs_task = KRSEval(filepath=filepath, question_type_filter=stratum)

        if len(krs_task) == 0:
            results[stratum] = {'krs': 0.0, 'exact_match': 0.0, 'token_f1': 0.0, 'num_evaluated': 0}
            continue

        metrics = compute_krs(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            krs_task=krs_task,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            max_problems=max_per_stratum,
            use_semantic_similarity=False,
            verbose=verbose,
        )

        results[stratum] = metrics.to_dict()

    # Compute overall (unfiltered)
    if verbose:
        print0("\nEvaluating overall...")

    overall_task = KRSEval(filepath=filepath)
    if len(overall_task) > 0:
        overall_metrics = compute_krs(
            model=model,
            tokenizer=tokenizer,
            engine=engine,
            krs_task=overall_task,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            max_problems=None,
            use_semantic_similarity=False,
            verbose=verbose,
        )
        results['overall'] = overall_metrics.to_dict()

    return results


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    from contextlib import nullcontext

    from nanochat.common import compute_init, compute_cleanup, print0, autodetect_device_type
    from nanochat.checkpoint_manager import load_model
    from nanochat.engine import Engine

    parser = argparse.ArgumentParser(description="KRS Evaluation for Contextual Distillation")
    parser.add_argument('-i', '--source', type=str, required=True, help="Model source: sft|mid|rl")
    parser.add_argument('-f', '--filepath', type=str, required=True, help="Path to KRS test JSONL")
    parser.add_argument('-d', '--dtype', type=str, default='bfloat16', choices=['float32', 'bfloat16'])
    parser.add_argument('-t', '--temperature', type=float, default=0.0)
    parser.add_argument('-m', '--max-new-tokens', type=int, default=256)
    parser.add_argument('-k', '--top-k', type=int, default=50)
    parser.add_argument('-g', '--model-tag', type=str, default=None, help='Model tag to load')
    parser.add_argument('-s', '--step', type=int, default=None, help='Step to load')
    parser.add_argument('-x', '--max-problems', type=int, default=None, help='Max problems to evaluate')
    parser.add_argument('--stratify-by', type=str, default=None, choices=['difficulty', 'question_type'],
                        help='Stratify results by metadata field')
    parser.add_argument('--semantic', action='store_true', help='Include semantic similarity (slower)')
    parser.add_argument('--device-type', type=str, default='', choices=['cuda', 'cpu', 'mps'])
    args = parser.parse_args()

    device_type = autodetect_device_type() if args.device_type == '' else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
    ptdtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
    autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=ptdtype) if device_type == "cuda" else nullcontext()

    model, tokenizer, meta = load_model(args.source, device, phase="eval", model_tag=args.model_tag, step=args.step)
    engine = Engine(model, tokenizer)

    with autocast_ctx:
        if args.stratify_by:
            results = compute_krs_by_strata(
                model=model,
                tokenizer=tokenizer,
                engine=engine,
                filepath=args.filepath,
                stratify_by=args.stratify_by,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                max_per_stratum=args.max_problems,
            )
            print0("\n" + "=" * 60)
            print0(f"Stratified KRS Results (by {args.stratify_by})")
            print0("=" * 60)
            for stratum, metrics in results.items():
                print0(f"\n{stratum.upper()}:")
                print0(f"  Exact Match: {metrics['exact_match']:.2%}")
                print0(f"  Token F1:    {metrics['token_f1']:.2%}")
                print0(f"  KRS:         {metrics['krs']:.2%}")
                print0(f"  N:           {metrics['num_evaluated']}")
        else:
            results = run_krs_eval(
                model=model,
                tokenizer=tokenizer,
                engine=engine,
                filepath=args.filepath,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                max_problems=args.max_problems,
                use_semantic_similarity=args.semantic,
            )

    # Log to report
    from nanochat.report import get_report
    get_report().log(section="KRS Evaluation " + args.source, data=[
        vars(args),
        results,
    ])

    compute_cleanup()
