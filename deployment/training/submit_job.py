#!/usr/bin/env python3
"""
Submit Vertex AI custom training jobs for nanochat.

Usage:
    python deployment/training/submit_job.py --config speedrun
    python deployment/training/submit_job.py --config speedrun --dry-run
    python deployment/training/submit_job.py --config run1000 --wandb-run my-experiment
    python deployment/training/submit_job.py --config distillation --depth 26

Examples:
    # Test configuration without submitting
    python deployment/training/submit_job.py --config speedrun --dry-run

    # Submit speedrun job with WandB logging
    python deployment/training/submit_job.py --config speedrun --wandb-run speedrun-v1

    # Submit with custom depth
    python deployment/training/submit_job.py --config speedrun --depth 24 --wandb-run d24-experiment
"""

import argparse
import os
import sys
import yaml
from datetime import datetime
from pathlib import Path


def load_config(config_name: str) -> dict:
    """Load job configuration from YAML file."""
    config_path = Path(__file__).parent.parent / "configs" / f"{config_name}.yaml"
    if not config_path.exists():
        available = [f.stem for f in (Path(__file__).parent.parent / "configs").glob("*.yaml")]
        print(f"Error: Config '{config_name}' not found")
        print(f"Available configs: {', '.join(available)}")
        sys.exit(1)

    with open(config_path) as f:
        return yaml.safe_load(f)


def validate_config(config: dict) -> list[str]:
    """Validate job configuration and return list of errors."""
    errors = []

    # Check required fields
    required_fields = ["project_id", "region", "machine", "container", "training"]
    for field in required_fields:
        if field not in config:
            errors.append(f"Missing required field: {field}")

    if "machine" in config:
        machine = config["machine"]
        if "type" not in machine:
            errors.append("Missing machine.type")
        if "accelerator_type" not in machine:
            errors.append("Missing machine.accelerator_type")
        if "accelerator_count" not in machine:
            errors.append("Missing machine.accelerator_count")

    if "container" in config:
        if "image_uri" not in config["container"]:
            errors.append("Missing container.image_uri")

    if "training" in config:
        training = config["training"]
        if "script" not in training:
            errors.append("Missing training.script")
        if "depth" not in training:
            errors.append("Missing training.depth")

    return errors


def check_container_exists(image_uri: str) -> bool:
    """Check if the container image exists in Artifact Registry."""
    import subprocess
    try:
        # Parse the image URI to extract registry info
        # Format: REGION-docker.pkg.dev/PROJECT/REPO/IMAGE:TAG
        result = subprocess.run(
            ["docker", "manifest", "inspect", image_uri],
            capture_output=True,
            timeout=30
        )
        return result.returncode == 0
    except Exception:
        return False  # Can't verify, proceed anyway


def check_gcs_path_accessible(gcs_path: str) -> bool:
    """Check if a GCS path is accessible."""
    import subprocess
    try:
        result = subprocess.run(
            ["gsutil", "ls", gcs_path],
            capture_output=True,
            timeout=30
        )
        return result.returncode == 0
    except Exception:
        return False


def submit_training_job(
    config: dict,
    wandb_run: str = "dummy",
    depth: int | None = None,
    dry_run: bool = False,
) -> str | None:
    """Submit a Vertex AI custom training job."""

    # Validate configuration
    errors = validate_config(config)
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)

    project_id = os.environ.get("GCP_PROJECT_ID", config.get("project_id"))
    region = os.environ.get("GCP_REGION", config.get("region", "us-central1"))

    # Override depth if specified
    if depth:
        config["training"]["depth"] = depth

    # Build training command
    train_depth = config["training"]["depth"]
    train_script = config["training"].get("script", "scripts.base_train")
    device_batch_size = config["training"].get("device_batch_size", 32)
    target_ratio = config["training"].get("target_param_data_ratio", 20)

    training_args = [
        "-m", train_script,
        "--",
    ]

    # Add script-specific base arguments
    # base_train uses --depth and --target-param-data-ratio
    # chat_distill and chat_sft use --source and --model-tag instead
    if "base_train" in train_script:
        training_args.extend([
            f"--depth={train_depth}",
            f"--target-param-data-ratio={target_ratio}",
            f"--device-batch-size={device_batch_size}",
        ])
    else:
        # For chat scripts, device-batch-size is added via extra_args if needed
        pass

    training_args.append(f"--run={wandb_run}")

    # Add any extra arguments from config
    for key, value in config["training"].get("extra_args", {}).items():
        training_args.append(f"--{key}={value}")

    # Machine configuration
    machine_config = config["machine"]
    machine_type = machine_config["type"]
    accelerator_type = machine_config["accelerator_type"]
    accelerator_count = machine_config["accelerator_count"]

    # Container image
    container_uri = config["container"]["image_uri"]

    # Environment variables
    env_vars = {
        "WANDB_RUN": wandb_run,
        "NPROC_PER_NODE": str(accelerator_count),
        "DATA_GCS_PATH": config.get("data_gcs_path", ""),
        "TOKENIZER_GCS_PATH": config.get("tokenizer_gcs_path", ""),
        "CHECKPOINT_GCS_PATH": config.get("checkpoint_gcs_path", ""),
        "OUTPUT_GCS_PATH": config.get("output_gcs_path", ""),
    }

    # Add WandB API key from environment if available
    if os.environ.get("WANDB_API_KEY"):
        env_vars["WANDB_API_KEY"] = os.environ["WANDB_API_KEY"]
    elif wandb_run != "dummy":
        print("")
        print("WARNING: WandB run name is set but WANDB_API_KEY is not in environment.")
        print("         The job will fail when trying to initialize WandB.")
        print("         Either:")
        print("           1. Set WANDB_API_KEY in your environment or deployment/.env")
        print("           2. Use --wandb-run=dummy to disable WandB logging")
        print("")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_name = f"nanochat-d{train_depth}-{timestamp}"

    # Print job summary
    print("")
    print("=" * 60)
    print("Vertex AI Training Job Configuration")
    print("=" * 60)
    print(f"Job Name:       {job_name}")
    print(f"Project:        {project_id}")
    print(f"Region:         {region}")
    print(f"Machine:        {machine_type}")
    print(f"Accelerators:   {accelerator_count}x {accelerator_type}")
    print(f"Container:      {container_uri}")
    print(f"Model Depth:    {train_depth}")
    print(f"WandB Run:      {wandb_run}")
    print("")
    print("Training Command:")
    print(f"  torchrun --standalone --nproc_per_node={accelerator_count} {' '.join(training_args)}")
    print("")

    if config.get("estimated_cost_usd"):
        print(f"Estimated Cost: ${config['estimated_cost_usd']}")
    if config.get("estimated_duration_hours"):
        print(f"Estimated Time: {config['estimated_duration_hours']} hours")
    print("")

    # Validation checks
    print("Validation Checks:")
    warnings = []

    # Check GCS paths
    for path_name in ["data_gcs_path", "tokenizer_gcs_path"]:
        gcs_path = config.get(path_name, "")
        if gcs_path:
            accessible = check_gcs_path_accessible(gcs_path)
            status = "OK" if accessible else "NOT FOUND"
            print(f"  {path_name}: {status}")
            if not accessible:
                warnings.append(f"GCS path not accessible: {gcs_path}")

    print("")

    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")
        print("")

    if dry_run:
        print("[DRY RUN] Would submit job with above configuration")
        print("")
        print("To submit for real, remove the --dry-run flag")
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
    job = aiplatform.CustomJob(
        display_name=job_name,
        worker_pool_specs=[{
            "machine_spec": {
                "machine_type": machine_type,
                "accelerator_type": accelerator_type,
                "accelerator_count": accelerator_count,
            },
            "replica_count": 1,
            "container_spec": {
                "image_uri": container_uri,
                "args": training_args,
                "env": [{"name": k, "value": v} for k, v in env_vars.items() if v],
            },
        }],
        staging_bucket=config.get("staging_bucket"),
        labels=config.get("labels", {}),
    )

    # Submit the job
    print("Submitting job to Vertex AI...")
    job.run(
        service_account=config.get("service_account"),
        tensorboard=config.get("tensorboard_instance"),
        sync=False,  # Don't wait for completion
    )

    print("")
    print("=" * 60)
    print("Job Submitted Successfully!")
    print("=" * 60)
    print(f"Job Name: {job_name}")
    print(f"Resource: {job.resource_name}")
    print("")
    print("Monitor in console:")
    print(f"  https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={project_id}")
    print("")
    print("Monitor via CLI:")
    print(f"  gcloud ai custom-jobs describe {job.resource_name.split('/')[-1]} --region={region}")
    print("")

    return job.resource_name


def main():
    parser = argparse.ArgumentParser(
        description="Submit Vertex AI training job for nanochat",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --config speedrun --dry-run     # Preview job without submitting
  %(prog)s --config speedrun               # Submit speedrun job
  %(prog)s --config run1000 --wandb-run v1 # Submit with WandB logging
        """
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Config name (speedrun, run1000, distillation)"
    )
    parser.add_argument(
        "--wandb-run",
        default="dummy",
        help="WandB run name ('dummy' disables WandB)"
    )
    parser.add_argument(
        "--depth",
        type=int,
        help="Override model depth from config"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print config without submitting"
    )
    args = parser.parse_args()

    # Load .env file if it exists
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key and value and not os.environ.get(key):
                        os.environ[key] = value

    config = load_config(args.config)
    submit_training_job(
        config=config,
        wandb_run=args.wandb_run,
        depth=args.depth,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
