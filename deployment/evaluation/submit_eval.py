#!/usr/bin/env python3
"""
Submit batch evaluation jobs on Vertex AI.

This script submits evaluation jobs to assess trained nanochat models
on various benchmarks (MMLU, ARC, GSM8K, etc.).

Usage:
    python deployment/evaluation/submit_eval.py --checkpoint gs://bucket/checkpoints/d20
    python deployment/evaluation/submit_eval.py --checkpoint gs://bucket/checkpoints/d20 --benchmarks MMLU ARC-Easy
    python deployment/evaluation/submit_eval.py --checkpoint gs://bucket/checkpoints/d20 --dry-run
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path


def load_env():
    """Load environment variables from .env file."""
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key and value and not os.environ.get(key):
                        os.environ[key] = value


def submit_eval_job(
    checkpoint_gcs_path: str,
    benchmarks: list[str],
    output_gcs_path: str | None = None,
    dry_run: bool = False,
) -> str | None:
    """Submit a Vertex AI evaluation job."""

    project_id = os.environ.get("GCP_PROJECT_ID", "nanochat-training")
    region = os.environ.get("GCP_REGION", "us-central1")

    # Default benchmarks
    if not benchmarks:
        benchmarks = ["MMLU", "ARC-Easy", "ARC-Challenge", "GSM8K"]

    # Derive model info from checkpoint path
    # Expected format: gs://bucket/checkpoints/tier/checkpoint_type/model_tag
    path_parts = checkpoint_gcs_path.rstrip("/").split("/")
    model_tag = path_parts[-1] if path_parts else "unknown"

    # Default output path
    if not output_gcs_path:
        output_bucket = os.environ.get("GCS_ARTIFACTS_BUCKET", f"gs://{project_id}-artifacts")
        output_gcs_path = f"{output_bucket}/eval_results/{model_tag}"

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_name = f"nanochat-eval-{model_tag}-{timestamp}"

    # Build evaluation command
    eval_args = [
        "-m", "scripts.chat_eval",
        "--",
        f"-a", ",".join(benchmarks),
    ]

    # Container image
    container_uri = os.environ.get(
        "CONTAINER_IMAGE",
        f"{region}-docker.pkg.dev/{project_id}/nanochat/training:latest"
    )

    # Environment variables
    env_vars = {
        "CHECKPOINT_GCS_PATH": checkpoint_gcs_path,
        "OUTPUT_GCS_PATH": output_gcs_path,
        "TOKENIZER_GCS_PATH": os.environ.get("TOKENIZER_GCS_PATH", ""),
        "NPROC_PER_NODE": "8",
    }

    # Print job summary
    print("")
    print("=" * 60)
    print("Vertex AI Evaluation Job Configuration")
    print("=" * 60)
    print(f"Job Name:       {job_name}")
    print(f"Project:        {project_id}")
    print(f"Region:         {region}")
    print(f"Checkpoint:     {checkpoint_gcs_path}")
    print(f"Benchmarks:     {', '.join(benchmarks)}")
    print(f"Output:         {output_gcs_path}")
    print(f"Container:      {container_uri}")
    print("")

    if dry_run:
        print("[DRY RUN] Would submit job with above configuration")
        return None

    # Import and initialize Vertex AI
    try:
        from google.cloud import aiplatform
    except ImportError:
        print("Error: google-cloud-aiplatform not installed")
        print("Install with: pip install google-cloud-aiplatform")
        sys.exit(1)

    aiplatform.init(project=project_id, location=region)

    # Create and submit job
    # Use smaller machine for evaluation (doesn't need as much memory)
    job = aiplatform.CustomJob(
        display_name=job_name,
        worker_pool_specs=[{
            "machine_spec": {
                "machine_type": "a2-highgpu-8g",
                "accelerator_type": "NVIDIA_TESLA_A100",
                "accelerator_count": 8,
            },
            "replica_count": 1,
            "container_spec": {
                "image_uri": container_uri,
                "args": eval_args,
                "env": [{"name": k, "value": v} for k, v in env_vars.items() if v],
            },
        }],
        labels={
            "job_type": "evaluation",
            "model_tag": model_tag,
        },
    )

    print("Submitting evaluation job...")
    job.run(
        service_account=os.environ.get("GCP_SERVICE_ACCOUNT"),
        sync=False,
    )

    print("")
    print("=" * 60)
    print("Evaluation Job Submitted!")
    print("=" * 60)
    print(f"Job: {job_name}")
    print(f"Results will be saved to: {output_gcs_path}")
    print("")

    return job.resource_name


def main():
    parser = argparse.ArgumentParser(description="Submit evaluation job")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="GCS path to model checkpoint"
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["MMLU", "ARC-Easy", "ARC-Challenge", "GSM8K"],
        help="Benchmarks to evaluate (default: MMLU ARC-Easy ARC-Challenge GSM8K)"
    )
    parser.add_argument(
        "--output",
        help="GCS path for evaluation results"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config without submitting"
    )
    args = parser.parse_args()

    load_env()

    submit_eval_job(
        checkpoint_gcs_path=args.checkpoint,
        benchmarks=args.benchmarks,
        output_gcs_path=args.output,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
