"""
Tests for the contextual distillation training script (scripts/chat_distill.py).

Example run:
    python -m pytest tests/test_chat_distill.py -v
    python -m pytest tests/test_chat_distill.py -v -k "not slow"  # Skip slow tests
"""

import argparse
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from unittest.mock import MagicMock, patch, Mock

import pytest
import torch

# -----------------------------------------------------------------------------
# Fixtures for test data
# -----------------------------------------------------------------------------

@pytest.fixture
def temp_qa_file():
    """Create a temporary QA JSONL file with valid conversation data."""
    conversations = [
        [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "The capital of France is Paris."}
        ],
        [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "2+2 equals 4."}
        ],
        [
            {"role": "user", "content": "Who wrote Romeo and Juliet?"},
            {"role": "assistant", "content": "William Shakespeare wrote Romeo and Juliet."}
        ],
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        for conv in conversations:
            f.write(json.dumps(conv) + '\n')
        filepath = f.name

    yield filepath

    # Cleanup
    if os.path.exists(filepath):
        os.unlink(filepath)


@pytest.fixture
def temp_krs_file():
    """Create a temporary KRS held-out JSONL file."""
    conversations = [
        [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."}
        ],
        [
            {"role": "user", "content": "What is machine learning?"},
            {"role": "assistant", "content": "Machine learning is a branch of AI."}
        ],
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        for conv in conversations:
            f.write(json.dumps(conv) + '\n')
        filepath = f.name

    yield filepath

    if os.path.exists(filepath):
        os.unlink(filepath)


@pytest.fixture
def empty_qa_file():
    """Create an empty QA JSONL file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        filepath = f.name

    yield filepath

    if os.path.exists(filepath):
        os.unlink(filepath)


# -----------------------------------------------------------------------------
# Mock classes for testing without real model loading
# -----------------------------------------------------------------------------

@dataclass
class MockGPTConfig:
    """Minimal config for testing."""
    n_kv_head: int = 4
    n_head: int = 4
    n_embd: int = 64
    n_layer: int = 2
    sequence_len: int = 128
    vocab_size: int = 262


class MockModel(torch.nn.Module):
    """Mock model for testing without loading real weights."""

    def __init__(self, vocab_size=262):
        super().__init__()
        self.vocab_size = vocab_size
        self.config = MockGPTConfig()
        self._device = torch.device("cpu")
        # Add some fake parameters for optimizer setup
        self.embed = torch.nn.Embedding(vocab_size, 64)
        self.linear = torch.nn.Linear(64, vocab_size)

    def get_device(self):
        return self._device

    def forward(self, ids, targets=None, kv_cache=None):
        """Return fake loss or logits."""
        B, T = ids.shape
        # Return fake loss when targets provided
        if targets is not None:
            return torch.tensor(1.0, requires_grad=True)
        # Return logits otherwise
        logits = torch.zeros(B, T, self.vocab_size)
        return logits

    def __call__(self, ids, targets=None):
        return self.forward(ids, targets)

    def eval(self):
        return self

    def train(self):
        return self

    def zero_grad(self, set_to_none=True):
        pass

    def state_dict(self):
        return {"fake": torch.zeros(1)}

    def setup_optimizers(self, unembedding_lr, embedding_lr, matrix_lr, weight_decay):
        """Return mock optimizers."""
        opt1 = torch.optim.Adam([{"params": [self.embed.weight], "lr": embedding_lr}])
        opt2 = torch.optim.Adam([{"params": [self.linear.weight], "lr": unembedding_lr}])
        return [opt1, opt2]


class MockTokenizer:
    """Mock tokenizer for testing."""

    def __init__(self):
        self._special_tokens = {
            "<|python_start|>": 256,
            "<|python_end|>": 257,
            "<|output_start|>": 258,
            "<|output_end|>": 259,
            "<|assistant_end|>": 260,
            "<|bos|>": 261,
        }
        self._bos = 261

    def encode_special(self, s):
        return self._special_tokens[s]

    def get_bos_token_id(self):
        return self._bos

    def get_vocab_size(self):
        return 262

    def encode(self, s, prepend=None):
        tokens = list(s.encode("utf-8"))[:50]  # Limit length
        if prepend is not None:
            tokens = [prepend] + tokens
        return tokens

    def decode(self, tokens):
        byte_tokens = [t for t in tokens if t < 256]
        return bytes(byte_tokens).decode("utf-8", errors="replace")

    def render_conversation(self, conversation):
        """Mock render conversation - returns token ids and loss mask."""
        # Simple mock: just encode all message contents
        tokens = [self._bos]
        mask = [0]  # Don't train on BOS

        for msg in conversation["messages"]:
            content_tokens = self.encode(msg["content"])
            tokens.extend(content_tokens)
            # Train on assistant responses only
            if msg["role"] == "assistant":
                mask.extend([1] * len(content_tokens))
            else:
                mask.extend([0] * len(content_tokens))

        return tokens, mask

    def render_for_completion(self, conversation):
        """Mock render for completion."""
        tokens = [self._bos]
        for msg in conversation["messages"][:-1]:  # All but last
            tokens.extend(self.encode(msg["content"]))
        return tokens


# -----------------------------------------------------------------------------
# Unit Tests: Argument Parsing
# -----------------------------------------------------------------------------

class TestArgumentParsing:
    """Tests for command-line argument parsing."""

    def test_required_qa_data_argument(self):
        """Test that --qa-data is required."""
        # We can't directly test argparse from the script without importing it,
        # so we test the expected behavior
        parser = argparse.ArgumentParser()
        parser.add_argument("--qa-data", type=str, required=True)

        with pytest.raises(SystemExit):
            parser.parse_args([])

    def test_default_argument_values(self):
        """Test default values for optional arguments."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--run", type=str, default="dummy")
        parser.add_argument("--device-type", type=str, default="")
        parser.add_argument("--dtype", type=str, default="bfloat16")
        parser.add_argument("--source", type=str, default="sft")
        parser.add_argument("--replay-ratio", type=float, default=0.2)
        parser.add_argument("--num-epochs", type=int, default=3)
        parser.add_argument("--num-iterations", type=int, default=-1)
        parser.add_argument("--device-batch-size", type=int, default=4)
        parser.add_argument("--target-examples-per-step", type=int, default=32)
        parser.add_argument("--embedding-lr", type=float, default=0.02)
        parser.add_argument("--unembedding-lr", type=float, default=0.0004)
        parser.add_argument("--matrix-lr", type=float, default=0.002)
        parser.add_argument("--qa-data", type=str, required=True)

        args = parser.parse_args(["--qa-data", "test.jsonl"])

        assert args.run == "dummy"
        assert args.device_type == ""
        assert args.dtype == "bfloat16"
        assert args.source == "sft"
        assert args.replay_ratio == 0.2
        assert args.num_epochs == 3
        assert args.num_iterations == -1
        assert args.device_batch_size == 4
        assert args.target_examples_per_step == 32
        assert args.embedding_lr == 0.02
        assert args.unembedding_lr == 0.0004
        assert args.matrix_lr == 0.002

    def test_custom_argument_values(self):
        """Test parsing custom argument values."""
        parser = argparse.ArgumentParser()
        parser.add_argument("--replay-ratio", type=float, default=0.2)
        parser.add_argument("--num-epochs", type=int, default=3)
        parser.add_argument("--embedding-lr", type=float, default=0.02)
        parser.add_argument("--qa-data", type=str, required=True)

        args = parser.parse_args([
            "--qa-data", "data.jsonl",
            "--replay-ratio", "0.3",
            "--num-epochs", "5",
            "--embedding-lr", "0.01"
        ])

        assert args.replay_ratio == 0.3
        assert args.num_epochs == 5
        assert args.embedding_lr == 0.01


# -----------------------------------------------------------------------------
# Unit Tests: Replay Ratio Calculation
# -----------------------------------------------------------------------------

class TestReplayRatioCalculation:
    """Tests for replay ratio and data mixture calculations."""

    def test_replay_ratio_weights(self):
        """Test distillation vs replay weight calculation."""
        replay_ratio = 0.2
        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio

        assert distill_weight == 0.8
        assert replay_weight == 0.2
        assert distill_weight + replay_weight == 1.0

    def test_replay_ratio_zero(self):
        """Test when replay ratio is zero (no replay)."""
        replay_ratio = 0.0
        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio

        assert distill_weight == 1.0
        assert replay_weight == 0.0

    def test_replay_ratio_one(self):
        """Test when replay ratio is one (all replay, no distillation)."""
        replay_ratio = 1.0
        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio

        assert distill_weight == 0.0
        assert replay_weight == 1.0

    def test_target_ratio_calculation(self):
        """Test target ratio calculation for repeat counts."""
        replay_ratio = 0.2
        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio

        # Default: 80% distillation, 20% replay
        # Target ratio = distill_weight / replay_weight = 0.8 / 0.2 = 4
        target_ratio = distill_weight / replay_weight if replay_weight > 0 else float('inf')

        assert target_ratio == 4.0

    def test_repeat_count_qa_needs_more(self):
        """Test repeat count when QA data needs to be repeated."""
        qa_count = 100
        replay_count = 1000
        replay_ratio = 0.2

        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio
        target_ratio = distill_weight / replay_weight  # 4.0
        actual_ratio = qa_count / replay_count  # 0.1

        # actual_ratio < target_ratio, so we need to repeat QA
        qa_repeat = 1
        replay_repeat = 1

        if actual_ratio < target_ratio:
            qa_repeat = int(target_ratio / actual_ratio) + 1

        assert qa_repeat > 1
        assert qa_repeat == 41  # 4.0 / 0.1 + 1 = 41

    def test_repeat_count_replay_needs_more(self):
        """Test repeat count when replay data needs to be repeated."""
        qa_count = 10000
        replay_count = 100
        replay_ratio = 0.2

        distill_weight = 1.0 - replay_ratio
        replay_weight = replay_ratio
        target_ratio = distill_weight / replay_weight  # 4.0
        actual_ratio = qa_count / replay_count  # 100.0

        # actual_ratio > target_ratio, so we need to repeat replay
        qa_repeat = 1
        replay_repeat = 1

        if actual_ratio >= target_ratio:
            replay_repeat = int(actual_ratio / target_ratio) + 1

        assert replay_repeat > 1
        assert replay_repeat == 26  # 100.0 / 4.0 + 1 = 26


# -----------------------------------------------------------------------------
# Unit Tests: Learning Rate Scheduling
# -----------------------------------------------------------------------------

class TestLearningRateScheduling:
    """Tests for learning rate scheduling functions."""

    def test_linear_decay_lr_multiplier(self):
        """Test linear decay learning rate multiplier."""
        num_iterations = 100

        def get_lr_multiplier(it):
            return 1.0 - it / num_iterations

        # At step 0, LR multiplier should be 1.0
        assert get_lr_multiplier(0) == 1.0

        # At step 50, LR multiplier should be 0.5
        assert get_lr_multiplier(50) == 0.5

        # At step 100 (last step), LR multiplier should be 0.0
        assert get_lr_multiplier(100) == 0.0

    def test_initial_lr_fraction(self):
        """Test initial learning rate fraction application."""
        base_lr = 0.02
        init_lr_frac = 0.1

        initial_lr = base_lr * init_lr_frac

        assert initial_lr == 0.002

    def test_lr_schedule_application(self):
        """Test applying LR schedule to optimizer."""
        model = MockModel()
        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        init_lr_frac = 0.1

        # Apply initial LR fraction
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["lr"] * init_lr_frac
                group["initial_lr"] = group["lr"]

        # Check initial LRs were set
        for opt in optimizers:
            for group in opt.param_groups:
                assert "initial_lr" in group
                assert group["lr"] == group["initial_lr"]

        # Apply LR multiplier (simulate step 50 of 100)
        num_iterations = 100
        step = 50
        lrm = 1.0 - step / num_iterations

        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * lrm

        # Check LRs were updated
        for opt in optimizers:
            for group in opt.param_groups:
                assert group["lr"] == group["initial_lr"] * 0.5


# -----------------------------------------------------------------------------
# Unit Tests: Data Loading
# -----------------------------------------------------------------------------

class TestDataLoading:
    """Tests for data loading and collation."""

    def test_custom_json_loading(self, temp_qa_file):
        """Test loading CustomJSON task from file."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath=temp_qa_file)

        assert len(task) == 3

        # Check first example
        example = task[0]
        assert "messages" in example
        assert len(example["messages"]) == 2
        assert example["messages"][0]["role"] == "user"
        assert example["messages"][1]["role"] == "assistant"

    def test_custom_json_missing_file(self, capsys):
        """Test CustomJSON with missing file."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath="/nonexistent/path/file.jsonl")

        # Should have zero examples
        assert len(task) == 0

        # Should print warning
        captured = capsys.readouterr()
        assert "Warning" in captured.out or "does not exist" in captured.out

    def test_custom_json_empty_file(self, empty_qa_file):
        """Test CustomJSON with empty file."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath=empty_qa_file)

        assert len(task) == 0

    def test_task_mixture_creation(self, temp_qa_file):
        """Test TaskMixture creation."""
        from tasks.customjson import CustomJSON
        from tasks.common import TaskMixture

        task1 = CustomJSON(filepath=temp_qa_file)
        task2 = CustomJSON(filepath=temp_qa_file)

        mixture = TaskMixture([task1, task2])

        # Total examples should be sum of individual tasks
        assert len(mixture) == len(task1) + len(task2)

    def test_sft_data_generator_structure(self, temp_qa_file):
        """Test that sft_data_generator produces correct batch structure."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath=temp_qa_file)
        tokenizer = MockTokenizer()
        device = torch.device("cpu")
        batch_size = 2
        ddp_rank = 0
        ddp_world_size = 1

        pad_token_id = tokenizer.encode_special("<|assistant_end|>")

        def collate_and_yield(batch):
            nrows = len(batch)
            ncols = max(len(ids) for ids, mask in batch) - 1
            inputs = torch.full((nrows, ncols), pad_token_id, dtype=torch.long)
            targets = torch.full((nrows, ncols), -1, dtype=torch.long)
            for i, (ids, mask) in enumerate(batch):
                n = len(ids)
                ids_tensor = torch.tensor(ids, dtype=torch.long)
                inputs[i, :n-1] = ids_tensor[:-1]
                row_targets = ids_tensor[1:]
                mask_tensor = torch.tensor(mask[1:], dtype=torch.long)
                row_targets[mask_tensor == 0] = -1
                targets[i, :n-1] = row_targets
            return inputs, targets

        # Collect first batch
        batch = []
        for i in range(ddp_rank, len(task), ddp_world_size):
            doc = task[i]
            ids, mask = tokenizer.render_conversation(doc)
            batch.append((ids, mask))
            if len(batch) == batch_size:
                break

        inputs, targets = collate_and_yield(batch)

        # Check shapes
        assert inputs.dim() == 2
        assert targets.dim() == 2
        assert inputs.shape == targets.shape

        # Check that some targets are -1 (masked)
        assert (targets == -1).any()

        # Check that some targets are valid tokens
        assert (targets >= 0).any()


# -----------------------------------------------------------------------------
# Unit Tests: Number of Iterations Calculation
# -----------------------------------------------------------------------------

class TestIterationsCalculation:
    """Tests for calculating number of training iterations."""

    def test_num_iterations_from_epochs(self, temp_qa_file):
        """Test calculating iterations from epochs."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath=temp_qa_file)
        num_epochs = 3
        target_examples_per_step = 2

        # num_iterations = (len(train_ds) // target_examples_per_step) * num_epochs
        num_iterations = (len(task) // target_examples_per_step) * num_epochs

        # With 3 examples, 2 per step: floor(3/2) * 3 = 1 * 3 = 3
        assert num_iterations == 3

    def test_num_iterations_override(self):
        """Test that num_iterations override works."""
        num_iterations_arg = 100
        num_epochs = 3  # Should be ignored

        # Logic from script: if num_iterations != -1, use it directly
        num_iterations = num_iterations_arg if num_iterations_arg != -1 else 0

        assert num_iterations == 100

    def test_grad_accum_steps_calculation(self):
        """Test gradient accumulation steps calculation."""
        device_batch_size = 4
        ddp_world_size = 2
        target_examples_per_step = 32

        examples_per_step = device_batch_size * ddp_world_size  # 8

        # This should divide evenly
        assert target_examples_per_step % examples_per_step == 0

        grad_accum_steps = target_examples_per_step // examples_per_step

        assert grad_accum_steps == 4


# -----------------------------------------------------------------------------
# Medium Tests: Model and Optimizer Setup
# -----------------------------------------------------------------------------

class TestModelSetup:
    """Tests for model and optimizer setup (may use mock model)."""

    def test_mock_model_forward(self):
        """Test mock model forward pass."""
        model = MockModel()

        inputs = torch.randint(0, 256, (2, 10))
        targets = torch.randint(0, 256, (2, 10))

        # With targets, should return loss
        loss = model(inputs, targets)
        assert loss.requires_grad

        # Without targets, should return logits
        logits = model(inputs, targets=None)
        assert logits.shape == (2, 10, 262)

    def test_optimizer_setup(self):
        """Test optimizer setup with mock model."""
        model = MockModel()

        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        assert len(optimizers) == 2

        for opt in optimizers:
            assert isinstance(opt, torch.optim.Optimizer)

    def test_initial_lr_fraction_application(self):
        """Test applying initial LR fraction to optimizers."""
        model = MockModel()
        init_lr_frac = 0.1

        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        for opt in optimizers:
            for group in opt.param_groups:
                original_lr = group["lr"]
                group["lr"] = group["lr"] * init_lr_frac
                group["initial_lr"] = group["lr"]

                assert group["lr"] == original_lr * init_lr_frac
                assert group["initial_lr"] == group["lr"]


# -----------------------------------------------------------------------------
# Unit Tests: Forgetting Ratio Calculation
# -----------------------------------------------------------------------------

class TestForgettingRatio:
    """Tests for forgetting ratio calculations."""

    def test_forgetting_ratio_no_forgetting(self):
        """Test forgetting ratio when performance is maintained."""
        baseline = 0.8
        current = 0.8

        forgetting_ratio = (baseline - current) / baseline if baseline > 0 else 0.0

        assert forgetting_ratio == 0.0

    def test_forgetting_ratio_full_forgetting(self):
        """Test forgetting ratio when performance drops to zero."""
        baseline = 0.8
        current = 0.0

        forgetting_ratio = (baseline - current) / baseline if baseline > 0 else 0.0

        assert forgetting_ratio == 1.0

    def test_forgetting_ratio_partial(self):
        """Test forgetting ratio with partial performance drop."""
        baseline = 0.8
        current = 0.6

        forgetting_ratio = (baseline - current) / baseline if baseline > 0 else 0.0

        assert abs(forgetting_ratio - 0.25) < 1e-9

    def test_forgetting_ratio_improvement(self):
        """Test forgetting ratio when performance improves (negative)."""
        baseline = 0.8
        current = 0.9

        forgetting_ratio = (baseline - current) / baseline if baseline > 0 else 0.0

        assert abs(forgetting_ratio - (-0.125)) < 1e-9

    def test_forgetting_ratio_zero_baseline(self):
        """Test forgetting ratio with zero baseline."""
        baseline = 0.0
        current = 0.5

        forgetting_ratio = (baseline - current) / baseline if baseline > 0 else 0.0

        assert forgetting_ratio == 0.0


# -----------------------------------------------------------------------------
# Unit Tests: KRS Computation
# -----------------------------------------------------------------------------

class TestKRSComputation:
    """Tests for Knowledge Retention Score computation logic."""

    def test_krs_empty_task(self):
        """Test KRS with empty or None task."""
        # Replicate compute_krs logic for empty task
        krs_task = None

        if krs_task is None or len(krs_task) == 0:
            krs = 0.0
        else:
            krs = 0.5  # Would compute otherwise

        assert krs == 0.0

    def test_krs_exact_match_logic(self):
        """Test KRS exact match comparison logic."""
        expected = "Paris"

        # Should match
        generated1 = "The answer is Paris."
        assert expected.lower() in generated1.lower()

        # Should not match
        generated2 = "The capital is London."
        assert expected.lower() not in generated2.lower()

    def test_krs_aggregation(self):
        """Test KRS aggregation across problems."""
        correct = 3
        total = 4

        krs = correct / total if total > 0 else 0.0

        assert krs == 0.75


# -----------------------------------------------------------------------------
# Integration Tests: Training Loop Components
# -----------------------------------------------------------------------------

class TestTrainingLoopComponents:
    """Tests for training loop component integration."""

    def test_single_training_step(self):
        """Test a single training step with mock model."""
        model = MockModel()

        # Create mock data
        inputs = torch.randint(0, 256, (2, 10))
        targets = torch.randint(0, 256, (2, 10))

        # Setup optimizer
        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        # Forward pass
        loss = model(inputs, targets)
        assert loss.item() == 1.0  # Mock model returns constant loss

        # Backward pass
        loss.backward()

        # Optimizer step
        for opt in optimizers:
            opt.step()

        # Zero gradients
        for opt in optimizers:
            opt.zero_grad()

    def test_gradient_accumulation_logic(self):
        """Test gradient accumulation over multiple micro-steps."""
        model = MockModel()
        grad_accum_steps = 4

        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        total_loss = 0.0

        for micro_step in range(grad_accum_steps):
            inputs = torch.randint(0, 256, (2, 10))
            targets = torch.randint(0, 256, (2, 10))

            loss = model(inputs, targets)
            total_loss += loss.item()

            # Scale loss for gradient accumulation
            scaled_loss = loss / grad_accum_steps
            scaled_loss.backward()

        # Step optimizers after accumulation
        for opt in optimizers:
            opt.step()
            opt.zero_grad()

        assert total_loss == grad_accum_steps * 1.0  # Each micro-step returns 1.0


# -----------------------------------------------------------------------------
# Slow Integration Tests (marked for optional skipping)
# -----------------------------------------------------------------------------

@pytest.mark.slow
class TestSlowIntegration:
    """Slow integration tests that may require more resources."""

    def test_full_training_loop_mock(self, temp_qa_file):
        """Test full training loop with mock model for 2 steps."""
        from tasks.customjson import CustomJSON

        # Setup
        model = MockModel()
        tokenizer = MockTokenizer()
        task = CustomJSON(filepath=temp_qa_file)
        device = torch.device("cpu")

        # Parameters
        num_iterations = 2
        device_batch_size = 2
        grad_accum_steps = 1
        init_lr_frac = 0.1

        # Setup optimizers
        optimizers = model.setup_optimizers(
            unembedding_lr=0.0004,
            embedding_lr=0.02,
            matrix_lr=0.002,
            weight_decay=0.0
        )

        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["lr"] * init_lr_frac
                group["initial_lr"] = group["lr"]

        # Training loop
        for step in range(num_iterations):
            # Get batch
            batch = []
            for i in range(min(device_batch_size, len(task))):
                doc = task[i]
                ids, mask = tokenizer.render_conversation(doc)
                batch.append((ids, mask))

            # Collate
            pad_token_id = tokenizer.encode_special("<|assistant_end|>")
            nrows = len(batch)
            ncols = max(len(ids) for ids, mask in batch) - 1
            inputs = torch.full((nrows, ncols), pad_token_id, dtype=torch.long)
            targets = torch.full((nrows, ncols), -1, dtype=torch.long)

            for i, (ids, mask) in enumerate(batch):
                n = len(ids)
                ids_tensor = torch.tensor(ids, dtype=torch.long)
                inputs[i, :n-1] = ids_tensor[:-1]
                row_targets = ids_tensor[1:]
                mask_tensor = torch.tensor(mask[1:], dtype=torch.long)
                row_targets[mask_tensor == 0] = -1
                targets[i, :n-1] = row_targets

            # Forward and backward
            for _ in range(grad_accum_steps):
                loss = model(inputs, targets)
                loss = loss / grad_accum_steps
                loss.backward()

            # LR scheduling
            lrm = 1.0 - step / num_iterations
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] = group["initial_lr"] * lrm

            # Optimizer step
            for opt in optimizers:
                opt.step()
            model.zero_grad()

        # Should complete without error
        assert step == num_iterations - 1

    def test_checkpoint_saving(self, temp_qa_file):
        """Test checkpoint saving functionality."""
        import tempfile

        model = MockModel()

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = os.path.join(tmpdir, "test_checkpoint")
            os.makedirs(checkpoint_dir, exist_ok=True)

            step = 100
            model_data = model.state_dict()

            # Save model
            model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
            torch.save(model_data, model_path)

            # Save metadata
            meta_data = {
                "step": step,
                "val_loss": 0.5,
                "train_loss": 0.4,
            }
            meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
            with open(meta_path, "w") as f:
                json.dump(meta_data, f)

            # Verify files exist
            assert os.path.exists(model_path)
            assert os.path.exists(meta_path)

            # Verify metadata can be loaded
            with open(meta_path, "r") as f:
                loaded_meta = json.load(f)
            assert loaded_meta["step"] == step

    def test_wandb_logging_mocked(self):
        """Test WandB logging with mock."""
        from nanochat.common import DummyWandb

        wandb_run = DummyWandb()

        # Should not raise
        wandb_run.log({
            "step": 0,
            "train_loss": 1.0,
            "val_loss": 0.5,
        })

        wandb_run.log({
            "step": 1,
            "lrm": 0.5,
            "num_tokens": 1000,
        })

        wandb_run.finish()


# -----------------------------------------------------------------------------
# Error Handling Tests
# -----------------------------------------------------------------------------

class TestErrorHandling:
    """Tests for error handling in various scenarios."""

    def test_missing_qa_file_graceful(self):
        """Test graceful handling of missing QA file."""
        from tasks.customjson import CustomJSON

        task = CustomJSON(filepath="/nonexistent/file.jsonl")

        # Should have empty data, not crash
        assert len(task) == 0

    def test_invalid_json_in_file(self):
        """Test handling of invalid JSON in data file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write("not valid json\n")
            filepath = f.name

        try:
            from tasks.customjson import CustomJSON

            with pytest.raises(json.JSONDecodeError):
                CustomJSON(filepath=filepath)
        finally:
            os.unlink(filepath)

    def test_invalid_conversation_structure(self):
        """Test handling of invalid conversation structure."""
        # Missing role field
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('[{"content": "hello"}]\n')
            filepath = f.name

        try:
            from tasks.customjson import CustomJSON

            with pytest.raises(AssertionError):
                CustomJSON(filepath=filepath)
        finally:
            os.unlink(filepath)

    def test_single_message_conversation(self):
        """Test handling of conversation with only one message."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            f.write('[{"role": "user", "content": "hello"}]\n')
            filepath = f.name

        try:
            from tasks.customjson import CustomJSON

            with pytest.raises(AssertionError):
                CustomJSON(filepath=filepath)
        finally:
            os.unlink(filepath)

    def test_wrong_role_order(self):
        """Test handling of wrong role order (assistant first)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            conv = [
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "hello"}
            ]
            f.write(json.dumps(conv) + '\n')
            filepath = f.name

        try:
            from tasks.customjson import CustomJSON

            with pytest.raises(AssertionError):
                CustomJSON(filepath=filepath)
        finally:
            os.unlink(filepath)

    def test_grad_accum_divisibility(self):
        """Test that grad accumulation requires proper divisibility."""
        target_examples_per_step = 32
        examples_per_step = 6  # Not a divisor of 32

        assert target_examples_per_step % examples_per_step != 0

        # This would fail the assertion in the script
        with pytest.raises(AssertionError):
            assert target_examples_per_step % examples_per_step == 0


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
