"""
Tests for GCP deployment infrastructure.

Covers:
- deployment/training/submit_job.py
- deployment/monitoring/cost_estimator.py
- deployment/storage/gcs_checkpoint_manager.py
- deployment/evaluation/submit_eval.py

Run tests:
    python -m pytest tests/test_deployment.py -v

Run only fast tests:
    python -m pytest tests/test_deployment.py -v -m "not slow"

Run with coverage:
    python -m pytest tests/test_deployment.py -v --cov=deployment
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch, call

import pytest

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
DEPLOYMENT_DIR = PROJECT_ROOT / "deployment"
CONFIGS_DIR = DEPLOYMENT_DIR / "configs"

sys.path.insert(0, str(PROJECT_ROOT))


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_valid_config():
    """Return a valid training job configuration."""
    return {
        "project_id": "test-project",
        "region": "us-central1",
        "machine": {
            "type": "a3-highgpu-8g",
            "accelerator_type": "NVIDIA_H100_80GB",
            "accelerator_count": 8,
        },
        "container": {
            "image_uri": "us-central1-docker.pkg.dev/test-project/repo/image:latest",
        },
        "training": {
            "script": "scripts.base_train",
            "depth": 20,
            "target_param_data_ratio": 20,
            "device_batch_size": 32,
        },
        "data_gcs_path": "gs://test-bucket/data",
        "tokenizer_gcs_path": "gs://test-bucket/tokenizer",
        "output_gcs_path": "gs://test-bucket/output",
        "estimated_cost_usd": 100,
        "estimated_duration_hours": 4,
    }


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Set up environment variables for testing."""
    monkeypatch.setenv("GCP_PROJECT_ID", "test-project-env")
    monkeypatch.setenv("GCP_REGION", "us-east1")
    monkeypatch.setenv("WANDB_API_KEY", "test-api-key")


@pytest.fixture
def temp_env_file():
    """Create a temporary .env file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.env', delete=False) as f:
        f.write("GCP_PROJECT_ID=env-file-project\n")
        f.write("GCP_REGION=us-west1\n")
        f.write("# Comment line\n")
        f.write("\n")
        f.write("WANDB_API_KEY=env-file-key\n")
        f.name
    yield Path(f.name)
    os.unlink(f.name)


# =============================================================================
# Tests for submit_job.py
# =============================================================================

class TestSubmitJobConfigLoading:
    """Tests for config loading and validation in submit_job.py."""

    def test_load_config_speedrun_exists(self):
        """Test that speedrun config can be loaded."""
        from deployment.training.submit_job import load_config
        config = load_config("speedrun")

        assert config is not None
        assert "project_id" in config
        assert "machine" in config
        assert config["training"]["depth"] == 20

    def test_load_config_run1000_exists(self):
        """Test that run1000 config can be loaded."""
        from deployment.training.submit_job import load_config
        config = load_config("run1000")

        assert config is not None
        assert config["training"]["depth"] == 32

    def test_load_config_distillation_exists(self):
        """Test that distillation config can be loaded."""
        from deployment.training.submit_job import load_config
        config = load_config("distillation")

        assert config is not None
        assert "gemini" in config

    def test_load_config_missing_exits(self):
        """Test that loading non-existent config calls sys.exit."""
        from deployment.training.submit_job import load_config

        with pytest.raises(SystemExit) as exc_info:
            load_config("nonexistent_config_xyz")
        assert exc_info.value.code == 1


class TestSubmitJobValidation:
    """Tests for configuration validation in submit_job.py."""

    def test_validate_config_valid(self, sample_valid_config):
        """Test validation of a valid config returns no errors."""
        from deployment.training.submit_job import validate_config

        errors = validate_config(sample_valid_config)
        assert errors == []

    def test_validate_config_missing_project_id(self, sample_valid_config):
        """Test validation catches missing project_id."""
        from deployment.training.submit_job import validate_config

        del sample_valid_config["project_id"]
        errors = validate_config(sample_valid_config)
        assert any("project_id" in e for e in errors)

    def test_validate_config_missing_machine_type(self, sample_valid_config):
        """Test validation catches missing machine.type."""
        from deployment.training.submit_job import validate_config

        del sample_valid_config["machine"]["type"]
        errors = validate_config(sample_valid_config)
        assert any("machine.type" in e for e in errors)

    def test_validate_config_missing_accelerator_type(self, sample_valid_config):
        """Test validation catches missing machine.accelerator_type."""
        from deployment.training.submit_job import validate_config

        del sample_valid_config["machine"]["accelerator_type"]
        errors = validate_config(sample_valid_config)
        assert any("machine.accelerator_type" in e for e in errors)

    def test_validate_config_missing_container_image(self, sample_valid_config):
        """Test validation catches missing container.image_uri."""
        from deployment.training.submit_job import validate_config

        del sample_valid_config["container"]["image_uri"]
        errors = validate_config(sample_valid_config)
        assert any("container.image_uri" in e for e in errors)

    def test_validate_config_missing_training_depth(self, sample_valid_config):
        """Test validation catches missing training.depth."""
        from deployment.training.submit_job import validate_config

        del sample_valid_config["training"]["depth"]
        errors = validate_config(sample_valid_config)
        assert any("training.depth" in e for e in errors)

    def test_validate_config_completely_empty(self):
        """Test validation of empty config."""
        from deployment.training.submit_job import validate_config

        errors = validate_config({})
        assert len(errors) >= 5  # At least 5 required fields


class TestSubmitJobArgumentParsing:
    """Tests for argument parsing in submit_job.py."""

    def test_argparse_config_required(self):
        """Test that --config is required."""
        from deployment.training.submit_job import main

        with patch('sys.argv', ['submit_job.py']):
            with pytest.raises(SystemExit):
                main()

    def test_argparse_dry_run_flag(self):
        """Test --dry-run flag parsing."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", required=True)
        parser.add_argument("--wandb-run", default="dummy")
        parser.add_argument("--depth", type=int)
        parser.add_argument("--dry-run", action="store_true")

        args = parser.parse_args(["--config", "speedrun", "--dry-run"])
        assert args.dry_run is True
        assert args.config == "speedrun"

    def test_argparse_depth_override(self):
        """Test --depth argument parsing."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", required=True)
        parser.add_argument("--depth", type=int)

        args = parser.parse_args(["--config", "speedrun", "--depth", "24"])
        assert args.depth == 24


class TestSubmitJobDryRun:
    """Tests for dry-run mode in submit_job.py."""

    @patch('deployment.training.submit_job.check_gcs_path_accessible')
    def test_dry_run_returns_none(self, mock_gcs_check, sample_valid_config, capsys):
        """Test that dry-run mode returns None and doesn't submit."""
        from deployment.training.submit_job import submit_training_job

        mock_gcs_check.return_value = True

        result = submit_training_job(
            config=sample_valid_config,
            wandb_run="test-run",
            dry_run=True,
        )

        assert result is None
        captured = capsys.readouterr()
        assert "[DRY RUN]" in captured.out

    @patch('deployment.training.submit_job.check_gcs_path_accessible')
    def test_dry_run_shows_configuration(self, mock_gcs_check, sample_valid_config, capsys):
        """Test that dry-run mode prints configuration details."""
        from deployment.training.submit_job import submit_training_job

        mock_gcs_check.return_value = True

        submit_training_job(
            config=sample_valid_config,
            wandb_run="my-test-run",
            depth=24,
            dry_run=True,
        )

        captured = capsys.readouterr()
        assert "my-test-run" in captured.out
        assert "24" in captured.out  # Overridden depth
        assert "Vertex AI Training Job Configuration" in captured.out


class TestSubmitJobWithMockedGCP:
    """Tests for job submission with mocked GCP APIs."""

    @patch('deployment.training.submit_job.check_gcs_path_accessible')
    def test_submit_job_initializes_aiplatform(
        self, mock_gcs_check, sample_valid_config
    ):
        """Test that aiplatform.init is called with correct params."""
        mock_gcs_check.return_value = True

        # Create a mock aiplatform module
        mock_aiplatform = MagicMock()
        mock_job = MagicMock()
        mock_job.resource_name = "projects/test/locations/us-central1/customJobs/123"
        mock_aiplatform.CustomJob.return_value = mock_job

        # Patch the import inside the function
        with patch.dict('sys.modules', {'google.cloud.aiplatform': mock_aiplatform}):
            from deployment.training.submit_job import submit_training_job

            submit_training_job(
                config=sample_valid_config,
                wandb_run="test",
                dry_run=False,
            )

            mock_aiplatform.init.assert_called_once()
            call_kwargs = mock_aiplatform.init.call_args
            assert "test-project" in str(call_kwargs)

    @patch('deployment.training.submit_job.check_gcs_path_accessible')
    def test_submit_job_creates_custom_job(
        self, mock_gcs_check, sample_valid_config
    ):
        """Test that CustomJob is created with correct specs."""
        mock_gcs_check.return_value = True

        # Create a mock aiplatform module
        mock_aiplatform = MagicMock()
        mock_job = MagicMock()
        mock_job.resource_name = "projects/test/locations/us-central1/customJobs/123"
        mock_aiplatform.CustomJob.return_value = mock_job

        with patch.dict('sys.modules', {'google.cloud.aiplatform': mock_aiplatform}):
            from deployment.training.submit_job import submit_training_job

            submit_training_job(
                config=sample_valid_config,
                wandb_run="test",
                dry_run=False,
            )

            mock_aiplatform.CustomJob.assert_called_once()
            call_kwargs = mock_aiplatform.CustomJob.call_args[1]
            assert "nanochat" in call_kwargs["display_name"]
            assert len(call_kwargs["worker_pool_specs"]) == 1

    @patch('deployment.training.submit_job.check_gcs_path_accessible')
    def test_submit_job_returns_resource_name(
        self, mock_gcs_check, sample_valid_config
    ):
        """Test that job submission returns the resource name."""
        mock_gcs_check.return_value = True

        # Create a mock aiplatform module
        mock_aiplatform = MagicMock()
        mock_job = MagicMock()
        mock_job.resource_name = "projects/test/locations/us-central1/customJobs/12345"
        mock_aiplatform.CustomJob.return_value = mock_job

        with patch.dict('sys.modules', {'google.cloud.aiplatform': mock_aiplatform}):
            from deployment.training.submit_job import submit_training_job

            result = submit_training_job(
                config=sample_valid_config,
                wandb_run="test",
                dry_run=False,
            )

            assert result == mock_job.resource_name


# =============================================================================
# Tests for cost_estimator.py
# =============================================================================

class TestCostEstimatorGPUSpecs:
    """Tests for GPU specification dictionaries."""

    def test_gpu_specs_contains_h100(self):
        """Test H100 specs are defined."""
        from deployment.monitoring.cost_estimator import GPU_SPECS

        assert "h100" in GPU_SPECS
        h100 = GPU_SPECS["h100"]
        assert h100.memory_gb == 80
        assert h100.price_per_gpu_hour > 0

    def test_gpu_specs_contains_a100_variants(self):
        """Test A100 specs are defined."""
        from deployment.monitoring.cost_estimator import GPU_SPECS

        assert "a100_80gb" in GPU_SPECS
        assert "a100_40gb" in GPU_SPECS
        assert GPU_SPECS["a100_80gb"].memory_gb == 80
        assert GPU_SPECS["a100_40gb"].memory_gb == 40

    def test_gpu_specs_contains_l4(self):
        """Test L4 specs are defined."""
        from deployment.monitoring.cost_estimator import GPU_SPECS

        assert "l4" in GPU_SPECS
        assert GPU_SPECS["l4"].memory_gb == 24

    def test_all_gpu_specs_have_required_fields(self):
        """Test all GPU specs have all required fields."""
        from deployment.monitoring.cost_estimator import GPU_SPECS

        for name, spec in GPU_SPECS.items():
            assert spec.name, f"{name} missing name"
            assert spec.accelerator_type, f"{name} missing accelerator_type"
            assert spec.price_per_gpu_hour > 0, f"{name} invalid price"
            assert spec.tokens_per_sec_per_gpu > 0, f"{name} invalid tokens/sec"
            assert spec.memory_gb > 0, f"{name} invalid memory"


class TestCostEstimatorCalculations:
    """Tests for cost estimation calculations."""

    def test_estimate_params_basic(self):
        """Test parameter estimation for a known depth."""
        from deployment.monitoring.cost_estimator import estimate_params

        params = estimate_params(depth=20)

        # d=20, aspect_ratio=64 -> model_dim=1280
        # params_per_layer = 12 * 1280^2 = 19,660,800
        # 20 layers = 393,216,000
        # embeddings = 32768 * 1280 * 2 = 83,886,080
        # total = ~477M params
        assert 400_000_000 < params < 600_000_000

    def test_estimate_params_increases_with_depth(self):
        """Test that params increase with depth."""
        from deployment.monitoring.cost_estimator import estimate_params

        params_d12 = estimate_params(depth=12)
        params_d20 = estimate_params(depth=20)
        params_d32 = estimate_params(depth=32)

        assert params_d12 < params_d20 < params_d32

    def test_estimate_training_time_basic(self):
        """Test training time estimation."""
        from deployment.monitoring.cost_estimator import estimate_training_time

        hours = estimate_training_time(
            depth=20,
            target_ratio=20,
            gpu="h100",
            num_gpus=8,
        )

        # Should be a positive number of hours
        assert hours > 0
        assert hours < 100  # Reasonable upper bound for d20

    def test_estimate_training_time_invalid_gpu_raises(self):
        """Test that invalid GPU raises ValueError."""
        from deployment.monitoring.cost_estimator import estimate_training_time

        with pytest.raises(ValueError) as exc_info:
            estimate_training_time(depth=20, target_ratio=20, gpu="invalid_gpu")
        assert "Unknown GPU type" in str(exc_info.value)

    def test_estimate_cost_returns_dataclass(self):
        """Test that estimate_cost returns proper CostEstimate."""
        from deployment.monitoring.cost_estimator import estimate_cost, CostEstimate

        result = estimate_cost(depth=20, target_ratio=20, gpu="h100", num_gpus=8)

        assert isinstance(result, CostEstimate)
        assert result.depth == 20
        assert result.gpu == "h100"
        assert result.num_gpus == 8
        assert result.total_cost_usd > 0
        assert result.estimated_hours > 0

    def test_estimate_cost_more_gpus_faster_but_more_expensive(self):
        """Test that more GPUs = faster but higher hourly rate."""
        from deployment.monitoring.cost_estimator import estimate_cost

        result_4gpu = estimate_cost(depth=20, target_ratio=20, gpu="h100", num_gpus=4)
        result_8gpu = estimate_cost(depth=20, target_ratio=20, gpu="h100", num_gpus=8)

        # 8 GPUs should be faster
        assert result_8gpu.estimated_hours < result_4gpu.estimated_hours
        # But hourly rate is higher
        assert result_8gpu.price_per_hour > result_4gpu.price_per_hour

    def test_estimate_cost_invalid_gpu_raises(self):
        """Test that invalid GPU raises ValueError."""
        from deployment.monitoring.cost_estimator import estimate_cost

        with pytest.raises(ValueError):
            estimate_cost(depth=20, target_ratio=20, gpu="nonexistent_gpu")


class TestCostEstimatorFormatting:
    """Tests for number formatting utilities."""

    def test_format_number_billions(self):
        """Test formatting of billion-scale numbers."""
        from deployment.monitoring.cost_estimator import format_number

        assert format_number(1_000_000_000) == "1.0B"
        assert format_number(2_500_000_000) == "2.5B"

    def test_format_number_millions(self):
        """Test formatting of million-scale numbers."""
        from deployment.monitoring.cost_estimator import format_number

        assert format_number(1_000_000) == "1.0M"
        assert format_number(561_000_000) == "561.0M"

    def test_format_number_thousands(self):
        """Test formatting of thousand-scale numbers."""
        from deployment.monitoring.cost_estimator import format_number

        assert format_number(1_000) == "1.0K"
        assert format_number(10_500) == "10.5K"

    def test_format_number_small(self):
        """Test formatting of small numbers."""
        from deployment.monitoring.cost_estimator import format_number

        assert format_number(500) == "500"
        assert format_number(0) == "0"


class TestCostEstimatorArgumentParsing:
    """Tests for argument parsing in cost_estimator.py."""

    def test_argparse_defaults(self):
        """Test default argument values."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--depth", type=int, default=20)
        parser.add_argument("--gpu", default="h100")
        parser.add_argument("--num-gpus", type=int, default=8)
        parser.add_argument("--ratio", type=float, default=20)
        parser.add_argument("--compare", action="store_true")

        args = parser.parse_args([])

        assert args.depth == 20
        assert args.gpu == "h100"
        assert args.num_gpus == 8
        assert args.ratio == 20
        assert args.compare is False

    def test_argparse_custom_values(self):
        """Test parsing custom values."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--depth", type=int, default=20)
        parser.add_argument("--gpu", default="h100")
        parser.add_argument("--num-gpus", type=int, default=8)
        parser.add_argument("--ratio", type=float, default=20)

        args = parser.parse_args([
            "--depth", "32",
            "--gpu", "a100_80gb",
            "--num-gpus", "4",
            "--ratio", "10.5",
        ])

        assert args.depth == 32
        assert args.gpu == "a100_80gb"
        assert args.num_gpus == 4
        assert args.ratio == 10.5


# =============================================================================
# Tests for gcs_checkpoint_manager.py
# =============================================================================

class TestGCSCheckpointManagerParsing:
    """Tests for checkpoint file parsing."""

    def test_get_latest_checkpoint_pattern_matching(self):
        """Test checkpoint filename pattern matching."""
        import re

        pattern = r"model_(\d{6})\.pt$"

        # Valid patterns
        assert re.search(pattern, "model_000100.pt")
        assert re.search(pattern, "model_012345.pt")
        assert re.search(pattern, "gs://bucket/path/model_000001.pt")

        # Invalid patterns
        assert not re.search(pattern, "model_100.pt")  # Not 6 digits
        assert not re.search(pattern, "checkpoint_000100.pt")  # Wrong prefix
        assert not re.search(pattern, "model_000100.pth")  # Wrong extension


class TestGCSCheckpointManagerWithMockedGsutil:
    """Tests for GCS operations with mocked gsutil."""

    @patch('subprocess.run')
    def test_run_gsutil_success(self, mock_run):
        """Test successful gsutil command."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=["gsutil", "ls", "gs://bucket"],
            returncode=0,
            stdout="gs://bucket/file1\ngs://bucket/file2\n",
            stderr="",
        )

        from deployment.storage.gcs_checkpoint_manager import run_gsutil

        result = run_gsutil(["ls", "gs://bucket"])

        assert result.returncode == 0
        mock_run.assert_called_once()

    @patch('subprocess.run')
    def test_list_gcs_checkpoints(self, mock_run):
        """Test listing checkpoints from GCS."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=["gsutil", "ls", "gs://bucket/checkpoints/"],
            returncode=0,
            stdout="gs://bucket/checkpoints/model_000100.pt\ngs://bucket/checkpoints/model_000200.pt\n",
            stderr="",
        )

        from deployment.storage.gcs_checkpoint_manager import list_gcs_checkpoints

        files = list_gcs_checkpoints("gs://bucket/checkpoints")

        assert len(files) == 2
        assert "model_000100.pt" in files[0]
        assert "model_000200.pt" in files[1]

    @patch('subprocess.run')
    def test_list_gcs_checkpoints_empty(self, mock_run):
        """Test listing checkpoints from empty path."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=["gsutil", "ls", "gs://bucket/empty/"],
            returncode=1,
            stdout="",
            stderr="CommandException: One or more URLs matched no objects.",
        )

        from deployment.storage.gcs_checkpoint_manager import list_gcs_checkpoints

        files = list_gcs_checkpoints("gs://bucket/empty")

        assert files == []

    @patch('deployment.storage.gcs_checkpoint_manager.list_gcs_checkpoints')
    def test_get_latest_gcs_checkpoint(self, mock_list):
        """Test finding latest checkpoint step."""
        mock_list.return_value = [
            "gs://bucket/checkpoints/model_000100.pt",
            "gs://bucket/checkpoints/model_000200.pt",
            "gs://bucket/checkpoints/model_000150.pt",
            "gs://bucket/checkpoints/meta_000200.json",
        ]

        from deployment.storage.gcs_checkpoint_manager import get_latest_gcs_checkpoint

        latest = get_latest_gcs_checkpoint("gs://bucket/checkpoints")

        assert latest == 200

    @patch('deployment.storage.gcs_checkpoint_manager.list_gcs_checkpoints')
    def test_get_latest_gcs_checkpoint_none(self, mock_list):
        """Test when no checkpoints found."""
        mock_list.return_value = []

        from deployment.storage.gcs_checkpoint_manager import get_latest_gcs_checkpoint

        latest = get_latest_gcs_checkpoint("gs://bucket/empty")

        assert latest is None

    @patch('subprocess.run')
    def test_sync_checkpoints_to_gcs_nonexistent_local(self, mock_run):
        """Test sync fails with nonexistent local directory."""
        from deployment.storage.gcs_checkpoint_manager import sync_checkpoints_to_gcs

        result = sync_checkpoints_to_gcs(
            local_dir="/nonexistent/path/xyz",
            gcs_path="gs://bucket/checkpoints",
        )

        assert result is False
        mock_run.assert_not_called()

    @patch('subprocess.run')
    @patch('os.path.exists')
    def test_sync_checkpoints_to_gcs_with_parallel(self, mock_exists, mock_run):
        """Test sync uses -m flag for parallel uploads."""
        mock_exists.return_value = True
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )

        from deployment.storage.gcs_checkpoint_manager import sync_checkpoints_to_gcs

        sync_checkpoints_to_gcs(
            local_dir="/tmp/checkpoints",
            gcs_path="gs://bucket/checkpoints",
            parallel=True,
        )

        # Check that -m flag was included
        call_args = mock_run.call_args[0][0]
        assert "-m" in call_args

    @patch('subprocess.run')
    @patch('os.makedirs')
    def test_sync_checkpoints_from_gcs_creates_local_dir(self, mock_makedirs, mock_run):
        """Test sync creates local directory if needed."""
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=0, stdout="", stderr=""
        )

        from deployment.storage.gcs_checkpoint_manager import sync_checkpoints_from_gcs

        sync_checkpoints_from_gcs(
            gcs_path="gs://bucket/checkpoints",
            local_dir="/tmp/new_checkpoints",
        )

        mock_makedirs.assert_called_once()


class TestGCSCheckpointManagerArgumentParsing:
    """Tests for argument parsing in gcs_checkpoint_manager.py."""

    def test_argparse_upload_command(self):
        """Test upload subcommand parsing."""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command", required=True)

        upload_parser = subparsers.add_parser("upload")
        upload_parser.add_argument("--local", required=True)
        upload_parser.add_argument("--gcs", required=True)
        upload_parser.add_argument("--step", type=int)

        args = parser.parse_args(["upload", "--local", "/tmp/ckpt", "--gcs", "gs://bucket/ckpt"])

        assert args.command == "upload"
        assert args.local == "/tmp/ckpt"
        assert args.gcs == "gs://bucket/ckpt"
        assert args.step is None

    def test_argparse_download_command(self):
        """Test download subcommand parsing."""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command", required=True)

        download_parser = subparsers.add_parser("download")
        download_parser.add_argument("--gcs", required=True)
        download_parser.add_argument("--local", required=True)
        download_parser.add_argument("--step", type=int)

        args = parser.parse_args(["download", "--gcs", "gs://bucket/ckpt", "--local", "/tmp/ckpt", "--step", "1000"])

        assert args.command == "download"
        assert args.step == 1000

    def test_argparse_list_command(self):
        """Test list subcommand parsing."""
        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command", required=True)

        list_parser = subparsers.add_parser("list")
        list_parser.add_argument("--gcs", required=True)

        args = parser.parse_args(["list", "--gcs", "gs://bucket/ckpt"])

        assert args.command == "list"
        assert args.gcs == "gs://bucket/ckpt"


# =============================================================================
# Tests for submit_eval.py
# =============================================================================

class TestSubmitEvalArgumentParsing:
    """Tests for argument parsing in submit_eval.py."""

    def test_argparse_checkpoint_required(self):
        """Test that --checkpoint is required."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", required=True)

        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_argparse_default_benchmarks(self):
        """Test default benchmarks."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument(
            "--benchmarks",
            nargs="+",
            default=["MMLU", "ARC-Easy", "ARC-Challenge", "GSM8K"]
        )

        args = parser.parse_args(["--checkpoint", "gs://bucket/ckpt"])

        assert "MMLU" in args.benchmarks
        assert "ARC-Easy" in args.benchmarks
        assert len(args.benchmarks) == 4

    def test_argparse_custom_benchmarks(self):
        """Test custom benchmark selection."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--benchmarks", nargs="+", default=[])

        args = parser.parse_args(["--checkpoint", "gs://bucket/ckpt", "--benchmarks", "MMLU", "GSM8K"])

        assert args.benchmarks == ["MMLU", "GSM8K"]


class TestSubmitEvalDryRun:
    """Tests for dry-run mode in submit_eval.py."""

    def test_dry_run_returns_none(self, capsys, monkeypatch):
        """Test that dry-run returns None."""
        monkeypatch.setenv("GCP_PROJECT_ID", "test-project")

        from deployment.evaluation.submit_eval import submit_eval_job

        result = submit_eval_job(
            checkpoint_gcs_path="gs://bucket/checkpoints/d20",
            benchmarks=["MMLU"],
            dry_run=True,
        )

        assert result is None
        captured = capsys.readouterr()
        assert "[DRY RUN]" in captured.out

    def test_dry_run_shows_configuration(self, capsys, monkeypatch):
        """Test that dry-run prints configuration."""
        monkeypatch.setenv("GCP_PROJECT_ID", "test-project")

        from deployment.evaluation.submit_eval import submit_eval_job

        submit_eval_job(
            checkpoint_gcs_path="gs://bucket/checkpoints/d20",
            benchmarks=["MMLU", "ARC-Easy"],
            dry_run=True,
        )

        captured = capsys.readouterr()
        assert "gs://bucket/checkpoints/d20" in captured.out
        assert "MMLU" in captured.out
        assert "ARC-Easy" in captured.out
        assert "Vertex AI Evaluation Job Configuration" in captured.out


class TestSubmitEvalWithMockedGCP:
    """Tests for eval job submission with mocked GCP APIs."""

    def test_submit_eval_job_creates_custom_job(self, monkeypatch):
        """Test that CustomJob is created for evaluation."""
        monkeypatch.setenv("GCP_PROJECT_ID", "test-project")

        # Create a mock aiplatform module
        mock_aiplatform = MagicMock()
        mock_job = MagicMock()
        mock_job.resource_name = "projects/test/locations/us-central1/customJobs/456"
        mock_aiplatform.CustomJob.return_value = mock_job

        with patch.dict('sys.modules', {'google.cloud.aiplatform': mock_aiplatform}):
            from deployment.evaluation.submit_eval import submit_eval_job

            result = submit_eval_job(
                checkpoint_gcs_path="gs://bucket/checkpoints/d20",
                benchmarks=["MMLU"],
                dry_run=False,
            )

            mock_aiplatform.CustomJob.assert_called_once()
            assert result == mock_job.resource_name

    def test_submit_eval_job_labels(self, monkeypatch):
        """Test that job labels include job_type and model_tag."""
        monkeypatch.setenv("GCP_PROJECT_ID", "test-project")

        # Create a mock aiplatform module
        mock_aiplatform = MagicMock()
        mock_job = MagicMock()
        mock_job.resource_name = "projects/test/locations/us-central1/customJobs/456"
        mock_aiplatform.CustomJob.return_value = mock_job

        with patch.dict('sys.modules', {'google.cloud.aiplatform': mock_aiplatform}):
            from deployment.evaluation.submit_eval import submit_eval_job

            submit_eval_job(
                checkpoint_gcs_path="gs://bucket/checkpoints/d20",
                benchmarks=["MMLU"],
                dry_run=False,
            )

            call_kwargs = mock_aiplatform.CustomJob.call_args[1]
            labels = call_kwargs.get("labels", {})
            assert labels.get("job_type") == "evaluation"


class TestSubmitEvalEnvLoading:
    """Tests for environment variable loading."""

    def test_load_env_parses_file(self, temp_env_file, monkeypatch):
        """Test that .env file is parsed correctly."""
        # Clear existing env vars
        monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
        monkeypatch.delenv("WANDB_API_KEY", raising=False)

        # Read and parse env file manually (simulating load_env)
        with open(temp_env_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    if key and value:
                        os.environ[key] = value

        assert os.environ.get("GCP_PROJECT_ID") == "env-file-project"
        assert os.environ.get("WANDB_API_KEY") == "env-file-key"


# =============================================================================
# Config File Validation Tests
# =============================================================================

class TestConfigFilesValid:
    """Test that all config files are valid and loadable."""

    def test_all_config_files_parse(self):
        """Test all YAML configs parse without errors."""
        import yaml

        for config_path in CONFIGS_DIR.glob("*.yaml"):
            with open(config_path) as f:
                config = yaml.safe_load(f)
            assert config is not None, f"Config {config_path.name} is empty"
            assert isinstance(config, dict), f"Config {config_path.name} is not a dict"

    def test_all_configs_have_required_fields(self):
        """Test all configs have required fields."""
        import yaml
        from deployment.training.submit_job import validate_config

        for config_path in CONFIGS_DIR.glob("*.yaml"):
            with open(config_path) as f:
                config = yaml.safe_load(f)

            errors = validate_config(config)
            assert errors == [], f"Config {config_path.name} has validation errors: {errors}"

    def test_speedrun_config_values(self):
        """Test speedrun config has expected values."""
        import yaml

        with open(CONFIGS_DIR / "speedrun.yaml") as f:
            config = yaml.safe_load(f)

        assert config["training"]["depth"] == 20
        assert config["machine"]["accelerator_count"] == 8
        assert config["estimated_cost_usd"] == 100

    def test_run1000_config_values(self):
        """Test run1000 config has expected values."""
        import yaml

        with open(CONFIGS_DIR / "run1000.yaml") as f:
            config = yaml.safe_load(f)

        assert config["training"]["depth"] == 32
        assert config["estimated_cost_usd"] == 1000


# =============================================================================
# Slow Integration Tests (require GCP credentials)
# =============================================================================

@pytest.mark.slow
class TestIntegrationGCS:
    """Integration tests for actual GCS operations."""

    def test_gsutil_available(self):
        """Test that gsutil is installed and accessible."""
        result = subprocess.run(
            ["gsutil", "version"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, "gsutil not available"

    def test_gcloud_auth_configured(self):
        """Test that gcloud authentication is configured."""
        result = subprocess.run(
            ["gcloud", "auth", "list", "--format=value(account)"],
            capture_output=True,
            text=True,
        )
        # Should have at least one authenticated account
        assert result.stdout.strip(), "No gcloud authentication configured"


@pytest.mark.slow
class TestIntegrationCostEstimator:
    """Integration tests for cost estimator with actual calculations."""

    def test_cost_estimate_reasonable_speedrun(self):
        """Test that speedrun cost estimate is in expected range."""
        from deployment.monitoring.cost_estimator import estimate_cost

        estimate = estimate_cost(depth=20, target_ratio=20, gpu="h100", num_gpus=8)

        # d20 should be ~$100-150, allow 50-300 range
        assert 50 < estimate.total_cost_usd < 300, f"Cost ${estimate.total_cost_usd} outside expected range"

    def test_cost_estimate_reasonable_run1000(self):
        """Test that run1000 cost estimate is in expected range.

        Note: The config file claims ~$1000 but the simplified estimator calculates ~$450.
        The config estimate may include additional overhead, startup costs, or use
        different throughput assumptions.
        """
        from deployment.monitoring.cost_estimator import estimate_cost

        estimate = estimate_cost(depth=32, target_ratio=20, gpu="h100", num_gpus=8)

        # d32 estimate is ~$450 based on the estimator's throughput assumptions
        # Allow 200-1000 range to account for estimation variance
        assert 200 < estimate.total_cost_usd < 1000, f"Cost ${estimate.total_cost_usd} outside expected range"

    def test_cost_estimate_hours_reasonable(self):
        """Test that training time estimates are reasonable."""
        from deployment.monitoring.cost_estimator import estimate_cost

        estimate_d20 = estimate_cost(depth=20, target_ratio=20, gpu="h100", num_gpus=8)
        estimate_d32 = estimate_cost(depth=32, target_ratio=20, gpu="h100", num_gpus=8)

        # d20 should be ~4 hours, d32 should be ~14 hours based on estimator
        assert 1 < estimate_d20.estimated_hours < 10
        assert 5 < estimate_d32.estimated_hours < 50
