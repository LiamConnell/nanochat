#!/usr/bin/env python3
"""
Cost estimation for nanochat training runs.

Provides estimates for training time and cost based on model depth,
GPU type, and training configuration.

Usage:
    python deployment/monitoring/cost_estimator.py --depth 20 --gpu h100
    python deployment/monitoring/cost_estimator.py --depth 32 --gpu a100 --ratio 20
    python deployment/monitoring/cost_estimator.py --compare
"""

import argparse
from dataclasses import dataclass


@dataclass
class GPUSpec:
    """GPU specification with pricing and performance."""
    name: str
    accelerator_type: str
    price_per_gpu_hour: float
    tokens_per_sec_per_gpu: int
    memory_gb: int


# GPU pricing (on-demand, us-central1, per hour)
# Prices as of January 2026 - verify current prices before use
GPU_SPECS = {
    "h100": GPUSpec(
        name="H100 80GB",
        accelerator_type="NVIDIA_H100_80GB",
        price_per_gpu_hour=3.93,
        tokens_per_sec_per_gpu=85000,
        memory_gb=80,
    ),
    "a100_80gb": GPUSpec(
        name="A100 80GB",
        accelerator_type="NVIDIA_A100_80GB",
        price_per_gpu_hour=3.67,
        tokens_per_sec_per_gpu=55000,
        memory_gb=80,
    ),
    "a100_40gb": GPUSpec(
        name="A100 40GB",
        accelerator_type="NVIDIA_TESLA_A100",
        price_per_gpu_hour=2.89,
        tokens_per_sec_per_gpu=45000,
        memory_gb=40,
    ),
    "l4": GPUSpec(
        name="L4",
        accelerator_type="NVIDIA_L4",
        price_per_gpu_hour=0.81,
        tokens_per_sec_per_gpu=15000,
        memory_gb=24,
    ),
}


def estimate_params(depth: int, aspect_ratio: int = 64) -> int:
    """
    Estimate number of parameters based on model depth.

    Based on nanochat's architecture where:
    - model_dim = depth * aspect_ratio
    - num_heads = model_dim / 128

    Args:
        depth: Number of transformer layers
        aspect_ratio: Ratio of model_dim to depth

    Returns:
        Estimated parameter count
    """
    model_dim = depth * aspect_ratio

    # Rough estimation based on nanochat architecture
    # Each layer has: attention (4 * d^2) + MLP (8 * d^2)
    params_per_layer = 12 * model_dim * model_dim

    # Embeddings: vocab_size * model_dim * 2 (embed + unembed)
    # Assuming vocab_size ~= 32768
    vocab_size = 32768
    embedding_params = vocab_size * model_dim * 2

    total_params = params_per_layer * depth + embedding_params
    return total_params


def estimate_training_time(
    depth: int,
    target_ratio: float,
    gpu: str,
    num_gpus: int = 8,
) -> float:
    """
    Estimate training time in hours.

    Args:
        depth: Model depth
        target_ratio: Token to parameter ratio (Chinchilla = 20)
        gpu: GPU type key
        num_gpus: Number of GPUs

    Returns:
        Estimated training time in hours
    """
    params = estimate_params(depth)
    target_tokens = int(target_ratio * params)

    spec = GPU_SPECS.get(gpu)
    if not spec:
        raise ValueError(f"Unknown GPU type: {gpu}")

    tokens_per_sec = spec.tokens_per_sec_per_gpu * num_gpus
    time_seconds = target_tokens / tokens_per_sec
    return time_seconds / 3600


@dataclass
class CostEstimate:
    """Training cost estimate."""
    depth: int
    estimated_params: int
    target_tokens: int
    gpu: str
    num_gpus: int
    estimated_hours: float
    price_per_hour: float
    total_cost_usd: float


def estimate_cost(
    depth: int,
    target_ratio: float,
    gpu: str,
    num_gpus: int = 8,
) -> CostEstimate:
    """
    Estimate total training cost.

    Args:
        depth: Model depth
        target_ratio: Token to parameter ratio
        gpu: GPU type key
        num_gpus: Number of GPUs

    Returns:
        CostEstimate with all details
    """
    spec = GPU_SPECS.get(gpu)
    if not spec:
        raise ValueError(f"Unknown GPU type: {gpu}")

    params = estimate_params(depth)
    target_tokens = int(target_ratio * params)
    hours = estimate_training_time(depth, target_ratio, gpu, num_gpus)
    price_per_hour = spec.price_per_gpu_hour * num_gpus
    total_cost = hours * price_per_hour

    return CostEstimate(
        depth=depth,
        estimated_params=params,
        target_tokens=target_tokens,
        gpu=gpu,
        num_gpus=num_gpus,
        estimated_hours=round(hours, 2),
        price_per_hour=round(price_per_hour, 2),
        total_cost_usd=round(total_cost, 2),
    )


def format_number(n: int) -> str:
    """Format large numbers with K/M/B suffixes."""
    if n >= 1e9:
        return f"{n/1e9:.1f}B"
    elif n >= 1e6:
        return f"{n/1e6:.1f}M"
    elif n >= 1e3:
        return f"{n/1e3:.1f}K"
    return str(n)


def print_estimate(estimate: CostEstimate):
    """Print a formatted cost estimate."""
    spec = GPU_SPECS[estimate.gpu]

    print("\n=== Training Cost Estimate ===")
    print(f"Model depth:       {estimate.depth}")
    print(f"Est. parameters:   {format_number(estimate.estimated_params)} ({estimate.estimated_params:,})")
    print(f"Target tokens:     {format_number(estimate.target_tokens)} ({estimate.target_tokens:,})")
    print(f"GPU config:        {estimate.num_gpus}x {spec.name}")
    print(f"Est. duration:     {estimate.estimated_hours:.1f} hours")
    print(f"Hourly rate:       ${estimate.price_per_hour:.2f}/hour")
    print(f"TOTAL COST:        ${estimate.total_cost_usd:.2f}")
    print("")


def print_comparison_table(gpu: str, num_gpus: int, ratio: float):
    """Print comparison table across model depths."""
    print(f"\n=== Cost Comparison ({num_gpus}x {GPU_SPECS[gpu].name}, ratio={ratio}) ===")
    print(f"{'Depth':>6} | {'Params':>10} | {'Tokens':>10} | {'Hours':>8} | {'Cost':>10}")
    print("-" * 55)

    for depth in [12, 16, 20, 24, 28, 32]:
        est = estimate_cost(depth, ratio, gpu, num_gpus)
        print(
            f"{depth:>6} | "
            f"{format_number(est.estimated_params):>10} | "
            f"{format_number(est.target_tokens):>10} | "
            f"{est.estimated_hours:>8.1f} | "
            f"${est.total_cost_usd:>9.2f}"
        )


def print_gpu_comparison(depth: int, ratio: float, num_gpus: int):
    """Print comparison table across GPU types."""
    print(f"\n=== GPU Comparison (d{depth}, ratio={ratio}, {num_gpus} GPUs) ===")
    print(f"{'GPU':>15} | {'$/GPU/hr':>9} | {'Hours':>8} | {'Cost':>10} | {'Memory':>8}")
    print("-" * 65)

    for gpu_key, spec in GPU_SPECS.items():
        est = estimate_cost(depth, ratio, gpu_key, num_gpus)
        print(
            f"{spec.name:>15} | "
            f"${spec.price_per_gpu_hour:>8.2f} | "
            f"{est.estimated_hours:>8.1f} | "
            f"${est.total_cost_usd:>9.2f} | "
            f"{spec.memory_gb:>6}GB"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Estimate nanochat training costs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --depth 20                    # Estimate cost for d20 model
  %(prog)s --depth 32 --gpu a100_80gb    # Use A100 80GB
  %(prog)s --compare                     # Show comparison tables
        """
    )
    parser.add_argument("--depth", type=int, default=20, help="Model depth")
    parser.add_argument(
        "--gpu",
        choices=list(GPU_SPECS.keys()),
        default="h100",
        help="GPU type"
    )
    parser.add_argument("--num-gpus", type=int, default=8, help="Number of GPUs")
    parser.add_argument(
        "--ratio",
        type=float,
        default=20,
        help="Tokens:params ratio (Chinchilla=20)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show comparison tables"
    )
    args = parser.parse_args()

    if args.compare:
        # Show comprehensive comparison
        print_comparison_table(args.gpu, args.num_gpus, args.ratio)
        print_gpu_comparison(args.depth, args.ratio, args.num_gpus)
    else:
        # Show single estimate
        estimate = estimate_cost(args.depth, args.ratio, args.gpu, args.num_gpus)
        print_estimate(estimate)
        print_comparison_table(args.gpu, args.num_gpus, args.ratio)


if __name__ == "__main__":
    main()
