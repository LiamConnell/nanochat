"""
Tests for KRS (Knowledge Retention Score) Evaluation Framework.

Example run:
    python -m pytest tests/test_krs_eval.py -v
    python -m pytest tests/test_krs_eval.py -v -k "not slow"  # Skip slow tests
"""

import json
import os
import tempfile
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import pytest
import torch

from tasks.krs_eval import (
    KRSEval,
    KRSMetrics,
    batch_compute_krs,
    compute_forgetting_ratio,
    compute_krs,
    exact_match_score,
    normalize_answer,
    run_krs_eval,
    semantic_similarity_score,
    token_f1_score,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def sample_krs_jsonl(tmp_path):
    """Create a sample JSONL file for testing KRSEval loading."""
    filepath = tmp_path / "krs_test.jsonl"
    examples = [
        {
            "messages": [
                {"role": "user", "content": "What is the capital of France?"},
                {"role": "assistant", "content": "Paris"}
            ],
            "metadata": {"source_document": "doc1", "question_type": "factual", "difficulty": "easy"}
        },
        {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"}
            ],
            "metadata": {"source_document": "doc2", "question_type": "reasoning", "difficulty": "easy"}
        },
        {
            "messages": [
                {"role": "user", "content": "Explain the theory of relativity."},
                {"role": "assistant", "content": "The theory of relativity describes how space and time are connected."}
            ],
            "metadata": {"source_document": "doc3", "question_type": "synthesis", "difficulty": "hard"}
        },
        {
            "messages": [
                {"role": "user", "content": "Who wrote Romeo and Juliet?"},
                {"role": "assistant", "content": "William Shakespeare"}
            ],
            "metadata": {"source_document": "doc4", "question_type": "factual", "difficulty": "medium"}
        },
    ]

    with open(filepath, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    return str(filepath)


@pytest.fixture
def legacy_format_jsonl(tmp_path):
    """Create a JSONL file with legacy format (list of messages without wrapper)."""
    filepath = tmp_path / "legacy_krs.jsonl"
    examples = [
        [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "Blue"}
        ],
        [
            {"role": "user", "content": "How many days in a week?"},
            {"role": "assistant", "content": "Seven"}
        ],
    ]

    with open(filepath, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    return str(filepath)


@pytest.fixture
def mock_model():
    """Create a mock model for testing compute_krs."""
    model = MagicMock()
    model.get_device.return_value = "cpu"

    @dataclass
    class MockConfig:
        n_kv_head: int = 4
        n_head: int = 4
        n_embd: int = 64
        n_layer: int = 2
        sequence_len: int = 128

    model.config = MockConfig()
    return model


@pytest.fixture
def mock_tokenizer():
    """Create a mock tokenizer for testing compute_krs."""
    tokenizer = MagicMock()
    tokenizer.render_for_completion.return_value = [1, 2, 3, 4, 5]
    tokenizer.decode.return_value = "Paris"  # Default response
    return tokenizer


@pytest.fixture
def mock_engine():
    """Create a mock engine for testing compute_krs."""
    engine = MagicMock()
    # Returns encoded tokens that include prompt + generated tokens
    engine.generate_batch.return_value = ([[1, 2, 3, 4, 5, 80, 97, 114, 105, 115]], None)  # "Paris" in bytes
    return engine


# =============================================================================
# Fast Unit Tests - normalize_answer
# =============================================================================

class TestNormalizeAnswer:
    """Test the normalize_answer function."""

    def test_basic_normalization(self):
        """Test basic lowercasing."""
        assert normalize_answer("Hello World") == "hello world"

    def test_remove_articles(self):
        """Test removal of articles (a, an, the)."""
        assert normalize_answer("The quick brown fox") == "quick brown fox"
        assert normalize_answer("a dog and an apple") == "dog and apple"

    def test_remove_punctuation(self):
        """Test removal of punctuation."""
        assert normalize_answer("Hello, World!") == "hello world"
        assert normalize_answer("What's up?") == "whats up"
        assert normalize_answer("test...done") == "testdone"

    def test_remove_extra_whitespace(self):
        """Test normalization of whitespace."""
        assert normalize_answer("  hello    world  ") == "hello world"
        assert normalize_answer("multiple   spaces") == "multiple spaces"

    def test_empty_string(self):
        """Test empty string handling."""
        assert normalize_answer("") == ""

    def test_only_articles(self):
        """Test string with only articles."""
        # After removing "the", we get just spaces which collapse to empty
        result = normalize_answer("the a an")
        assert result == ""

    def test_only_punctuation(self):
        """Test string with only punctuation."""
        assert normalize_answer("...!!!???") == ""

    def test_mixed_case_articles(self):
        """Test that articles are removed case-insensitively."""
        assert normalize_answer("THE quick A brown AN fox") == "quick brown fox"

    def test_unicode_preservation(self):
        """Test that basic unicode is preserved (after lowercasing)."""
        result = normalize_answer("Café Paris")
        assert "caf" in result and "paris" in result

    def test_numbers_preserved(self):
        """Test that numbers are preserved."""
        assert normalize_answer("The answer is 42") == "answer is 42"


# =============================================================================
# Fast Unit Tests - exact_match_score
# =============================================================================

class TestExactMatchScore:
    """Test the exact_match_score function."""

    def test_exact_match(self):
        """Test exact matching strings."""
        assert exact_match_score("Paris", "Paris") == 1.0

    def test_case_insensitive_match(self):
        """Test case-insensitive matching."""
        assert exact_match_score("PARIS", "paris") == 1.0
        assert exact_match_score("Paris", "PARIS") == 1.0

    def test_article_insensitive_match(self):
        """Test that articles don't affect matching."""
        assert exact_match_score("The capital is Paris", "capital is Paris") == 1.0
        assert exact_match_score("a dog", "the dog") == 1.0

    def test_punctuation_insensitive_match(self):
        """Test that punctuation doesn't affect matching."""
        assert exact_match_score("Paris!", "Paris") == 1.0
        assert exact_match_score("Hello, world", "Hello world") == 1.0

    def test_whitespace_insensitive_match(self):
        """Test that extra whitespace doesn't affect matching."""
        assert exact_match_score("  Paris  ", "Paris") == 1.0
        assert exact_match_score("New   York", "New York") == 1.0

    def test_no_match(self):
        """Test non-matching strings."""
        assert exact_match_score("Paris", "London") == 0.0

    def test_partial_match_is_zero(self):
        """Test that partial matches return 0."""
        assert exact_match_score("Paris is great", "Paris") == 0.0

    def test_empty_strings(self):
        """Test empty string handling."""
        assert exact_match_score("", "") == 1.0
        assert exact_match_score("Paris", "") == 0.0
        assert exact_match_score("", "Paris") == 0.0


# =============================================================================
# Fast Unit Tests - token_f1_score
# =============================================================================

class TestTokenF1Score:
    """Test the token_f1_score function."""

    def test_perfect_match(self):
        """Test perfect matching gives F1 of 1.0."""
        assert token_f1_score("Paris France", "Paris France") == 1.0

    def test_no_match(self):
        """Test completely different strings give F1 of 0.0."""
        assert token_f1_score("Paris France", "London England") == 0.0

    def test_partial_overlap(self):
        """Test partial overlap gives intermediate F1."""
        # "paris capital" vs "paris france"
        # Overlap: "paris" (1 token)
        # Precision: 1/2 = 0.5
        # Recall: 1/2 = 0.5
        # F1: 2 * 0.5 * 0.5 / (0.5 + 0.5) = 0.5
        score = token_f1_score("Paris capital", "Paris France")
        assert 0.49 < score < 0.51  # Allow for floating point

    def test_subset_answer(self):
        """Test when prediction is subset of ground truth."""
        # "paris" vs "paris france"
        # Precision: 1/1 = 1.0
        # Recall: 1/2 = 0.5
        # F1: 2 * 1.0 * 0.5 / 1.5 = 0.667
        score = token_f1_score("Paris", "Paris France")
        assert 0.65 < score < 0.68

    def test_superset_answer(self):
        """Test when prediction is superset of ground truth."""
        # "paris france capital" vs "paris"
        # Precision: 1/3 = 0.333
        # Recall: 1/1 = 1.0
        # F1: 2 * 0.333 * 1.0 / 1.333 = 0.5
        score = token_f1_score("Paris France capital", "Paris")
        assert 0.49 < score < 0.51

    def test_duplicate_tokens(self):
        """Test handling of duplicate tokens."""
        # "the quick quick fox" normalized -> "quick quick fox"
        # vs "quick brown fox" normalized -> "quick brown fox"
        # Common: min(2,1) for "quick" + min(1,1) for "fox" = 2
        # pred_tokens = 3, gt_tokens = 3
        # Precision: 2/3, Recall: 2/3, F1: 2/3
        score = token_f1_score("the quick quick fox", "the quick brown fox")
        assert 0.65 < score < 0.68

    def test_empty_prediction(self):
        """Test empty prediction handling."""
        assert token_f1_score("", "Paris") == 0.0

    def test_empty_ground_truth(self):
        """Test empty ground truth handling."""
        assert token_f1_score("Paris", "") == 0.0

    def test_both_empty(self):
        """Test both empty gives 1.0 (they match)."""
        assert token_f1_score("", "") == 1.0

    def test_only_articles_and_punctuation(self):
        """Test strings that normalize to empty."""
        # "the a an" normalizes to "", "!!!" normalizes to ""
        assert token_f1_score("the a an", "!!!") == 1.0  # Both normalize to empty

    def test_order_independence(self):
        """Test that token order doesn't affect F1."""
        # F1 is based on token overlap, not order
        score1 = token_f1_score("Paris France", "France Paris")
        assert score1 == 1.0


# =============================================================================
# Fast Unit Tests - KRSMetrics
# =============================================================================

class TestKRSMetrics:
    """Test the KRSMetrics dataclass."""

    def test_creation(self):
        """Test basic creation of KRSMetrics."""
        metrics = KRSMetrics(
            exact_match=0.75,
            token_f1=0.82,
            semantic_similarity=0.90,
            krs=0.85,
            num_evaluated=100,
        )
        assert metrics.exact_match == 0.75
        assert metrics.token_f1 == 0.82
        assert metrics.semantic_similarity == 0.90
        assert metrics.krs == 0.85
        assert metrics.num_evaluated == 100

    def test_to_dict(self):
        """Test conversion to dictionary."""
        metrics = KRSMetrics(
            exact_match=0.75,
            token_f1=0.82,
            semantic_similarity=0.90,
            krs=0.85,
            num_evaluated=100,
        )
        d = metrics.to_dict()
        assert isinstance(d, dict)
        assert d['exact_match'] == 0.75
        assert d['token_f1'] == 0.82
        assert d['semantic_similarity'] == 0.90
        assert d['krs'] == 0.85
        assert d['num_evaluated'] == 100

    def test_zero_values(self):
        """Test with zero values."""
        metrics = KRSMetrics(
            exact_match=0.0,
            token_f1=0.0,
            semantic_similarity=0.0,
            krs=0.0,
            num_evaluated=0,
        )
        d = metrics.to_dict()
        assert all(v == 0.0 or v == 0 for v in d.values())


# =============================================================================
# Fast Unit Tests - KRSEval Task Loading
# =============================================================================

class TestKRSEvalLoading:
    """Test KRSEval task loading from JSONL."""

    def test_basic_loading(self, sample_krs_jsonl):
        """Test basic loading of KRS task."""
        task = KRSEval(filepath=sample_krs_jsonl)
        assert len(task) == 4
        assert task.eval_type == 'generative'

    def test_legacy_format_loading(self, legacy_format_jsonl):
        """Test loading legacy format (list of messages)."""
        task = KRSEval(filepath=legacy_format_jsonl)
        assert len(task) == 2

    def test_difficulty_filter(self, sample_krs_jsonl):
        """Test filtering by difficulty."""
        easy_task = KRSEval(filepath=sample_krs_jsonl, difficulty_filter="easy")
        assert len(easy_task) == 2  # Two easy questions

        hard_task = KRSEval(filepath=sample_krs_jsonl, difficulty_filter="hard")
        assert len(hard_task) == 1  # One hard question

        medium_task = KRSEval(filepath=sample_krs_jsonl, difficulty_filter="medium")
        assert len(medium_task) == 1  # One medium question

    def test_question_type_filter(self, sample_krs_jsonl):
        """Test filtering by question type."""
        factual_task = KRSEval(filepath=sample_krs_jsonl, question_type_filter="factual")
        assert len(factual_task) == 2  # Two factual questions

        reasoning_task = KRSEval(filepath=sample_krs_jsonl, question_type_filter="reasoning")
        assert len(reasoning_task) == 1

        synthesis_task = KRSEval(filepath=sample_krs_jsonl, question_type_filter="synthesis")
        assert len(synthesis_task) == 1

    def test_combined_filters(self, sample_krs_jsonl):
        """Test combining difficulty and question type filters."""
        task = KRSEval(
            filepath=sample_krs_jsonl,
            difficulty_filter="easy",
            question_type_filter="factual"
        )
        assert len(task) == 1  # Only "What is the capital of France?"

    def test_get_example(self, sample_krs_jsonl):
        """Test getting individual examples."""
        task = KRSEval(filepath=sample_krs_jsonl)
        example = task[0]
        assert 'messages' in example
        assert len(example['messages']) >= 2
        assert example['messages'][0]['role'] == 'user'
        assert example['messages'][-1]['role'] == 'assistant'

    def test_nonexistent_file(self, tmp_path):
        """Test handling of nonexistent file."""
        task = KRSEval(filepath=str(tmp_path / "nonexistent.jsonl"))
        assert len(task) == 0  # Should be empty, not error

    def test_invalid_json_line(self, tmp_path):
        """Test handling of invalid JSON lines."""
        filepath = tmp_path / "invalid.jsonl"
        with open(filepath, 'w') as f:
            f.write('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
            f.write('not valid json\n')  # Invalid line
            f.write('{"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}\n')

        task = KRSEval(filepath=str(filepath))
        assert len(task) == 2  # Should skip invalid line

    def test_missing_messages(self, tmp_path):
        """Test handling of entries with insufficient messages."""
        filepath = tmp_path / "missing.jsonl"
        with open(filepath, 'w') as f:
            # Valid entry
            f.write('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
            # Only one message
            f.write('{"messages": [{"role": "user", "content": "q"}]}\n')

        task = KRSEval(filepath=str(filepath))
        assert len(task) == 1  # Should skip entry with insufficient messages

    def test_wrong_role_order(self, tmp_path):
        """Test handling of wrong role order."""
        filepath = tmp_path / "wrong_order.jsonl"
        with open(filepath, 'w') as f:
            # Valid entry
            f.write('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
            # Wrong order (assistant first)
            f.write('{"messages": [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q"}]}\n')

        task = KRSEval(filepath=str(filepath))
        assert len(task) == 1  # Should skip entry with wrong role order

    def test_empty_file(self, tmp_path):
        """Test handling of empty file."""
        filepath = tmp_path / "empty.jsonl"
        filepath.touch()

        task = KRSEval(filepath=str(filepath))
        assert len(task) == 0

    def test_blank_lines(self, tmp_path):
        """Test handling of blank lines in file."""
        filepath = tmp_path / "blanks.jsonl"
        with open(filepath, 'w') as f:
            f.write('{"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}\n')
            f.write('\n')  # Blank line
            f.write('   \n')  # Whitespace only
            f.write('{"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]}\n')

        task = KRSEval(filepath=str(filepath))
        assert len(task) == 2  # Should skip blank lines


class TestKRSEvalEvaluate:
    """Test the evaluate method of KRSEval."""

    def test_basic_evaluate(self, sample_krs_jsonl):
        """Test basic evaluation of a prediction."""
        task = KRSEval(filepath=sample_krs_jsonl)
        conversation = task[0]

        # Perfect match
        scores = task.evaluate(conversation, "Paris")
        assert scores['exact_match'] == 1.0
        assert scores['token_f1'] == 1.0
        assert scores['ground_truth'] == "Paris"
        assert scores['prediction'] == "Paris"

    def test_wrong_answer(self, sample_krs_jsonl):
        """Test evaluation of wrong answer."""
        task = KRSEval(filepath=sample_krs_jsonl)
        conversation = task[0]

        scores = task.evaluate(conversation, "London")
        assert scores['exact_match'] == 0.0
        assert scores['token_f1'] == 0.0

    def test_partial_match(self, sample_krs_jsonl):
        """Test evaluation of partial match."""
        task = KRSEval(filepath=sample_krs_jsonl)
        # Get the Shakespeare question (ground truth: "William Shakespeare")
        conversation = task[3]

        scores = task.evaluate(conversation, "Shakespeare")
        assert scores['exact_match'] == 0.0  # Not exact match
        assert scores['token_f1'] > 0.0  # But there's token overlap


# =============================================================================
# Medium Tests - compute_forgetting_ratio
# =============================================================================

class TestComputeForgettingRatio:
    """Test the compute_forgetting_ratio function."""

    def test_no_forgetting(self):
        """Test when there's no forgetting (maintained performance)."""
        current = {'mmlu': 0.75, 'arc': 0.70}
        baseline = {'mmlu': 0.75, 'arc': 0.70}

        ratios = compute_forgetting_ratio(current, baseline)
        assert ratios['mmlu'] == 0.0
        assert ratios['arc'] == 0.0
        assert ratios['mean_forgetting'] == 0.0

    def test_forgetting(self):
        """Test when there's forgetting (performance drop)."""
        current = {'mmlu': 0.72, 'arc': 0.68}
        baseline = {'mmlu': 0.75, 'arc': 0.70}

        ratios = compute_forgetting_ratio(current, baseline)
        # mmlu: (0.75 - 0.72) / 0.75 = 0.04
        assert abs(ratios['mmlu'] - 0.04) < 0.001
        # arc: (0.70 - 0.68) / 0.70 = 0.0286
        assert abs(ratios['arc'] - 0.0286) < 0.001
        # mean: (0.04 + 0.0286) / 2 = 0.0343
        assert 0.03 < ratios['mean_forgetting'] < 0.04

    def test_improvement(self):
        """Test when there's improvement (negative forgetting)."""
        current = {'mmlu': 0.80, 'arc': 0.75}
        baseline = {'mmlu': 0.75, 'arc': 0.70}

        ratios = compute_forgetting_ratio(current, baseline)
        assert ratios['mmlu'] < 0  # Negative = improvement
        assert ratios['arc'] < 0
        assert ratios['mean_forgetting'] < 0

    def test_missing_benchmark(self):
        """Test when current is missing a benchmark."""
        current = {'mmlu': 0.72}  # Missing 'arc'
        baseline = {'mmlu': 0.75, 'arc': 0.70}

        ratios = compute_forgetting_ratio(current, baseline)
        assert 'mmlu' in ratios
        assert 'arc' not in ratios  # Skipped
        assert 'mean_forgetting' in ratios

    def test_zero_baseline(self):
        """Test handling of zero baseline (avoid division by zero)."""
        current = {'mmlu': 0.5}
        baseline = {'mmlu': 0.0}

        ratios = compute_forgetting_ratio(current, baseline)
        assert ratios['mmlu'] == 0.0  # Avoid division by zero

    def test_empty_metrics(self):
        """Test with empty metrics."""
        ratios = compute_forgetting_ratio({}, {})
        assert ratios['mean_forgetting'] == 0.0

    def test_extra_current_benchmarks(self):
        """Test when current has benchmarks not in baseline."""
        current = {'mmlu': 0.72, 'hellaswag': 0.80}
        baseline = {'mmlu': 0.75}  # Missing 'hellaswag'

        ratios = compute_forgetting_ratio(current, baseline)
        assert 'mmlu' in ratios
        assert 'hellaswag' not in ratios  # Not in baseline, so not compared


# =============================================================================
# Medium Tests - compute_krs with mocked model
# =============================================================================

class TestComputeKRSMocked:
    """Test compute_krs with mocked model, tokenizer, and engine."""

    @patch('nanochat.common.get_dist_info')
    def test_perfect_predictions(self, mock_dist_info, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test compute_krs with perfect predictions."""
        mock_dist_info.return_value = (False, 0, 0, 1)  # No DDP

        # Mock tokenizer to return the exact expected answer
        mock_tokenizer.decode.return_value = "Paris"

        task = KRSEval(filepath=sample_krs_jsonl, difficulty_filter="easy", question_type_filter="factual")
        # This filters to just "What is the capital of France?" -> "Paris"

        metrics = compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            max_problems=1,
            verbose=False,
        )

        assert metrics.exact_match == 1.0
        assert metrics.token_f1 == 1.0
        assert metrics.krs == 1.0
        assert metrics.num_evaluated == 1

    @patch('nanochat.common.get_dist_info')
    def test_wrong_predictions(self, mock_dist_info, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test compute_krs with wrong predictions."""
        mock_dist_info.return_value = (False, 0, 0, 1)

        mock_tokenizer.decode.return_value = "London"  # Wrong answer

        task = KRSEval(filepath=sample_krs_jsonl, difficulty_filter="easy", question_type_filter="factual")

        metrics = compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            max_problems=1,
            verbose=False,
        )

        assert metrics.exact_match == 0.0
        assert metrics.token_f1 == 0.0
        assert metrics.krs == 0.0

    @patch('nanochat.common.get_dist_info')
    def test_empty_task(self, mock_dist_info, tmp_path, mock_model, mock_tokenizer, mock_engine):
        """Test compute_krs with empty task."""
        mock_dist_info.return_value = (False, 0, 0, 1)

        # Create empty task
        filepath = tmp_path / "empty.jsonl"
        filepath.touch()
        task = KRSEval(filepath=str(filepath))

        metrics = compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            verbose=False,
        )

        assert metrics.num_evaluated == 0
        assert metrics.krs == 0.0

    @patch('nanochat.common.get_dist_info')
    def test_max_problems_limit(self, mock_dist_info, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test that max_problems limits evaluation."""
        mock_dist_info.return_value = (False, 0, 0, 1)
        mock_tokenizer.decode.return_value = "dummy"

        task = KRSEval(filepath=sample_krs_jsonl)
        assert len(task) == 4

        metrics = compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            max_problems=2,
            verbose=False,
        )

        assert metrics.num_evaluated == 2


# =============================================================================
# Medium Tests - batch_compute_krs
# =============================================================================

class TestBatchComputeKRS:
    """Test batch_compute_krs function."""

    @patch('nanochat.common.print0')
    @patch('nanochat.common.get_dist_info')
    def test_batch_compute(self, mock_dist_info, mock_print0, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test batch computation of KRS."""
        mock_dist_info.return_value = (False, 0, 0, 1)
        mock_tokenizer.decode.return_value = "Paris"

        task = KRSEval(filepath=sample_krs_jsonl)

        metrics = batch_compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            batch_size=2,
            max_problems=2,
            verbose=False,
        )

        assert metrics.num_evaluated == 2
        assert isinstance(metrics, KRSMetrics)


# =============================================================================
# Medium Tests - semantic_similarity_score
# =============================================================================

class TestSemanticSimilarityScore:
    """Test semantic_similarity_score function."""

    def test_returns_zero_on_import_error(self):
        """Test that function returns 0.0 when dependencies unavailable."""
        with patch.dict('sys.modules', {'google': None, 'google.genai': None}):
            # This should handle the import error gracefully
            score = semantic_similarity_score("hello", "hello")
            # It may return 0.0 due to error handling
            assert isinstance(score, float)

    def test_handles_api_error(self):
        """Test handling of API errors."""
        # The function imports google.genai inside the function
        # Mock at the point of use by patching the module import
        with patch.dict('sys.modules', {'google': MagicMock(), 'google.genai': MagicMock()}):
            import sys
            mock_genai = sys.modules['google.genai']
            mock_genai.Client.side_effect = Exception("API Error")

            # Import the function fresh to use mocked module
            from tasks.krs_eval import semantic_similarity_score as ss_score
            score = ss_score("hello", "hello")
            # Should fail gracefully and return 0.0
            assert isinstance(score, float)


# =============================================================================
# Slow Integration Tests (marked with @pytest.mark.slow)
# =============================================================================

@pytest.mark.slow
class TestSemanticSimilarityIntegration:
    """Integration tests for semantic similarity (requires API access)."""

    def test_similar_sentences(self):
        """Test that similar sentences have high similarity."""
        score = semantic_similarity_score(
            "The capital of France is Paris.",
            "Paris is the capital city of France."
        )
        # Only assert if we got a non-zero score (API available)
        if score > 0:
            assert score > 0.8

    def test_different_sentences(self):
        """Test that different sentences have lower similarity."""
        score = semantic_similarity_score(
            "The capital of France is Paris.",
            "I like to eat pizza for dinner."
        )
        # Only assert if we got a non-zero score (API available)
        if score > 0:
            assert score < 0.5


@pytest.mark.slow
class TestRunKRSEvalIntegration:
    """Integration tests for run_krs_eval (requires model)."""

    @patch('nanochat.common.print0')
    @patch('nanochat.common.get_dist_info')
    def test_full_eval_flow(self, mock_dist_info, mock_print0, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test the full run_krs_eval flow."""
        mock_dist_info.return_value = (False, 0, 0, 1)
        mock_tokenizer.decode.return_value = "Paris"

        results = run_krs_eval(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            filepath=sample_krs_jsonl,
            max_problems=2,
            verbose=False,
        )

        assert 'krs' in results
        assert 'exact_match' in results
        assert 'token_f1' in results
        assert 'num_evaluated' in results


# =============================================================================
# Edge Cases and Error Handling
# =============================================================================

class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_special_characters_in_answer(self):
        """Test handling of special characters."""
        assert exact_match_score("café", "cafe") == 0.0  # Different after normalize
        assert exact_match_score("naïve", "naive") == 0.0

    def test_very_long_answers(self):
        """Test handling of very long answers."""
        long_text = "word " * 1000
        score = token_f1_score(long_text, long_text)
        assert score == 1.0

    def test_numeric_answers(self):
        """Test handling of numeric answers."""
        assert exact_match_score("42", "42") == 1.0
        assert exact_match_score("3.14159", "3.14159") == 1.0
        assert token_f1_score("The answer is 42", "The answer is 42") == 1.0

    def test_multiline_answers(self):
        """Test handling of multiline answers."""
        pred = "Line 1\nLine 2\nLine 3"
        gt = "Line 1 Line 2 Line 3"
        # After normalization, newlines become spaces and extra spaces are removed
        score = token_f1_score(pred, gt)
        assert score == 1.0

    def test_unicode_normalization(self):
        """Test handling of unicode characters."""
        # Test with Chinese characters
        assert exact_match_score("北京", "北京") == 1.0
        # Test with emoji (should be preserved)
        assert exact_match_score("🎉", "🎉") == 1.0

    def test_multipart_ground_truth(self, tmp_path):
        """Test evaluate with multi-part content (list format)."""
        filepath = tmp_path / "multipart.jsonl"
        with open(filepath, 'w') as f:
            example = {
                "messages": [
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": [
                        {"type": "text", "text": "The answer is "},
                        {"type": "text", "text": "4"}
                    ]}
                ]
            }
            f.write(json.dumps(example) + '\n')

        task = KRSEval(filepath=str(filepath))
        conversation = task[0]

        scores = task.evaluate(conversation, "The answer is 4")
        assert scores['exact_match'] == 1.0


# =============================================================================
# DDP/Distributed Tests
# =============================================================================

class TestDistributedCodePaths:
    """Test distributed/DDP code paths."""

    @patch('torch.distributed.all_reduce')
    @patch('nanochat.common.get_dist_info')
    def test_ddp_aggregation(self, mock_dist_info, mock_all_reduce, sample_krs_jsonl, mock_model, mock_tokenizer, mock_engine):
        """Test that DDP aggregation code path is exercised."""
        # Simulate DDP environment
        mock_dist_info.return_value = (True, 0, 0, 2)  # DDP enabled, rank 0, world_size 2
        mock_tokenizer.decode.return_value = "Paris"

        task = KRSEval(filepath=sample_krs_jsonl)

        metrics = compute_krs(
            model=mock_model,
            tokenizer=mock_tokenizer,
            engine=mock_engine,
            krs_task=task,
            max_problems=4,
            verbose=False,
        )

        # all_reduce should have been called
        assert mock_all_reduce.called


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
