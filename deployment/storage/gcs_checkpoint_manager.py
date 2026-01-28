#!/usr/bin/env python3
"""
GCS-aware checkpoint management for nanochat.

This module provides utilities for syncing checkpoints between local storage
and Google Cloud Storage, with support for checkpoint discovery and resume.

Usage:
    from deployment.storage.gcs_checkpoint_manager import (
        sync_checkpoints_to_gcs,
        sync_checkpoints_from_gcs,
        get_latest_gcs_checkpoint,
    )

    # Upload checkpoints after training
    sync_checkpoints_to_gcs(
        local_dir="~/.cache/nanochat/base_checkpoints/d20",
        gcs_path="gs://bucket/checkpoints/d20"
    )

    # Download for resume
    sync_checkpoints_from_gcs(
        gcs_path="gs://bucket/checkpoints/d20",
        local_dir="~/.cache/nanochat/base_checkpoints/d20"
    )

    # Find latest checkpoint step
    latest_step = get_latest_gcs_checkpoint("gs://bucket/checkpoints/d20")
"""

import os
import re
import subprocess
from pathlib import Path


def run_gsutil(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run a gsutil command and return the result."""
    cmd = ["gsutil"] + args
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=check,
    )


def sync_checkpoints_to_gcs(
    local_dir: str,
    gcs_path: str,
    delete: bool = False,
    parallel: bool = True,
) -> bool:
    """
    Sync local checkpoints to GCS.

    Args:
        local_dir: Local directory containing checkpoints
        gcs_path: GCS destination path (gs://bucket/path)
        delete: If True, delete files in GCS that don't exist locally
        parallel: If True, use parallel upload (-m flag)

    Returns:
        True if sync succeeded, False otherwise
    """
    local_dir = os.path.expanduser(local_dir)

    if not os.path.exists(local_dir):
        print(f"Error: Local directory does not exist: {local_dir}")
        return False

    args = []
    if parallel:
        args.append("-m")
    args.extend(["rsync", "-r"])
    if delete:
        args.append("-d")
    args.extend([local_dir, gcs_path])

    print(f"Syncing {local_dir} -> {gcs_path}")
    result = run_gsutil(args, check=False)

    if result.returncode == 0:
        print(f"Sync completed successfully")
        return True
    else:
        print(f"Sync failed: {result.stderr}")
        return False


def sync_checkpoints_from_gcs(
    gcs_path: str,
    local_dir: str,
    parallel: bool = True,
) -> bool:
    """
    Download checkpoints from GCS to local directory.

    Args:
        gcs_path: GCS source path (gs://bucket/path)
        local_dir: Local destination directory
        parallel: If True, use parallel download (-m flag)

    Returns:
        True if sync succeeded, False otherwise
    """
    local_dir = os.path.expanduser(local_dir)
    os.makedirs(local_dir, exist_ok=True)

    args = []
    if parallel:
        args.append("-m")
    args.extend(["rsync", "-r", gcs_path, local_dir])

    print(f"Syncing {gcs_path} -> {local_dir}")
    result = run_gsutil(args, check=False)

    if result.returncode == 0:
        print(f"Sync completed successfully")
        return True
    else:
        print(f"Sync failed: {result.stderr}")
        return False


def list_gcs_checkpoints(gcs_path: str) -> list[str]:
    """
    List available checkpoint files in GCS.

    Args:
        gcs_path: GCS path to list (gs://bucket/path)

    Returns:
        List of file paths in GCS
    """
    result = run_gsutil(["ls", f"{gcs_path}/"], check=False)

    if result.returncode != 0:
        return []

    return [line.strip() for line in result.stdout.split("\n") if line.strip()]


def get_latest_gcs_checkpoint(gcs_path: str) -> int | None:
    """
    Find the latest checkpoint step number in GCS.

    Args:
        gcs_path: GCS path containing checkpoints

    Returns:
        Latest step number, or None if no checkpoints found
    """
    files = list_gcs_checkpoints(gcs_path)

    # Filter to model files and extract step numbers
    steps = []
    for f in files:
        # Match model_NNNNNN.pt pattern
        match = re.search(r"model_(\d{6})\.pt$", f)
        if match:
            steps.append(int(match.group(1)))

    return max(steps) if steps else None


def get_checkpoint_info(gcs_path: str) -> dict | None:
    """
    Get metadata about a checkpoint from GCS.

    Args:
        gcs_path: GCS path to checkpoint directory

    Returns:
        Dictionary with checkpoint info, or None if not found
    """
    latest_step = get_latest_gcs_checkpoint(gcs_path)
    if latest_step is None:
        return None

    # Try to read metadata file
    meta_path = f"{gcs_path}/meta_{latest_step:06d}.json"
    result = run_gsutil(["cat", meta_path], check=False)

    if result.returncode == 0:
        import json
        try:
            meta = json.loads(result.stdout)
            return {
                "step": latest_step,
                "gcs_path": gcs_path,
                "metadata": meta,
            }
        except json.JSONDecodeError:
            pass

    return {
        "step": latest_step,
        "gcs_path": gcs_path,
        "metadata": None,
    }


def download_checkpoint(
    gcs_path: str,
    local_dir: str,
    step: int | None = None,
) -> str | None:
    """
    Download a specific checkpoint from GCS.

    Args:
        gcs_path: GCS path to checkpoint directory
        local_dir: Local destination directory
        step: Specific step to download (None = latest)

    Returns:
        Local path to downloaded checkpoint, or None if failed
    """
    if step is None:
        step = get_latest_gcs_checkpoint(gcs_path)
        if step is None:
            print(f"No checkpoints found in {gcs_path}")
            return None

    local_dir = os.path.expanduser(local_dir)
    os.makedirs(local_dir, exist_ok=True)

    # Download model, metadata, and optionally optimizer state
    files_to_download = [
        f"model_{step:06d}.pt",
        f"meta_{step:06d}.json",
    ]

    for filename in files_to_download:
        src = f"{gcs_path}/{filename}"
        dst = os.path.join(local_dir, filename)

        result = run_gsutil(["cp", src, dst], check=False)
        if result.returncode != 0:
            print(f"Warning: Failed to download {filename}")

    return local_dir


def upload_checkpoint(
    local_dir: str,
    gcs_path: str,
    step: int | None = None,
) -> bool:
    """
    Upload a specific checkpoint to GCS.

    Args:
        local_dir: Local checkpoint directory
        gcs_path: GCS destination path
        step: Specific step to upload (None = upload all)

    Returns:
        True if upload succeeded
    """
    local_dir = os.path.expanduser(local_dir)

    if not os.path.exists(local_dir):
        print(f"Error: Local directory does not exist: {local_dir}")
        return False

    if step is not None:
        # Upload specific step
        files_to_upload = [
            f"model_{step:06d}.pt",
            f"meta_{step:06d}.json",
        ]
        for filename in files_to_upload:
            src = os.path.join(local_dir, filename)
            if os.path.exists(src):
                dst = f"{gcs_path}/{filename}"
                result = run_gsutil(["-m", "cp", src, dst], check=False)
                if result.returncode != 0:
                    print(f"Warning: Failed to upload {filename}")
        return True
    else:
        # Upload all
        return sync_checkpoints_to_gcs(local_dir, gcs_path)


def main():
    """CLI interface for checkpoint management."""
    import argparse

    parser = argparse.ArgumentParser(description="GCS checkpoint management")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Upload command
    upload_parser = subparsers.add_parser("upload", help="Upload checkpoints to GCS")
    upload_parser.add_argument("--local", required=True, help="Local checkpoint directory")
    upload_parser.add_argument("--gcs", required=True, help="GCS destination path")
    upload_parser.add_argument("--step", type=int, help="Specific step to upload")

    # Download command
    download_parser = subparsers.add_parser("download", help="Download checkpoints from GCS")
    download_parser.add_argument("--gcs", required=True, help="GCS source path")
    download_parser.add_argument("--local", required=True, help="Local destination directory")
    download_parser.add_argument("--step", type=int, help="Specific step to download")

    # List command
    list_parser = subparsers.add_parser("list", help="List checkpoints in GCS")
    list_parser.add_argument("--gcs", required=True, help="GCS path to list")

    # Info command
    info_parser = subparsers.add_parser("info", help="Get checkpoint info")
    info_parser.add_argument("--gcs", required=True, help="GCS checkpoint path")

    args = parser.parse_args()

    if args.command == "upload":
        success = upload_checkpoint(args.local, args.gcs, args.step)
        exit(0 if success else 1)

    elif args.command == "download":
        result = download_checkpoint(args.gcs, args.local, args.step)
        exit(0 if result else 1)

    elif args.command == "list":
        files = list_gcs_checkpoints(args.gcs)
        latest = get_latest_gcs_checkpoint(args.gcs)
        print(f"Checkpoints in {args.gcs}:")
        for f in files:
            print(f"  {f}")
        if latest:
            print(f"\nLatest step: {latest}")

    elif args.command == "info":
        info = get_checkpoint_info(args.gcs)
        if info:
            print(f"Checkpoint: {info['gcs_path']}")
            print(f"Latest step: {info['step']}")
            if info.get("metadata"):
                print(f"Metadata: {info['metadata']}")
        else:
            print(f"No checkpoint found at {args.gcs}")
            exit(1)


if __name__ == "__main__":
    main()
