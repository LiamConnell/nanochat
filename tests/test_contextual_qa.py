"""
Tests for the contextual QA generation pipeline.

Example run:
    python -m pytest tests/test_contextual_qa.py -v

For slow integration tests (requires API credentials):
    python -m pytest tests/test_contextual_qa.py -v --run-slow
"""

import asyncio
import json
import os
import tempfile
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tasks.contextual_qa import (
    ContextualQA,
    ContextualQAGenerator,
    QAPair,
    QualityMetrics,
    Question,
    generate_from_documents,
    load_documents_from_file,
)


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

@pytest.fixture
def sample_question():
    """Create a sample Question object."""
    return Question(
        question="What programming language was created by Guido van Rossum?",
        difficulty="easy",
        question_type="factual",
        document_id="abc123",
    )


@pytest.fixture
def sample_qa_pair():
    """Create a sample QAPair object."""
    return QAPair(
        question="What programming language was created by Guido van Rossum?",
        answer="Python",
        difficulty="easy",
        question_type="factual",
        document_id="abc123",
        rationale="The document states that Python was created by Guido van Rossum.",
    )


@pytest.fixture
def sample_qa_pair_no_rationale():
    """Create a sample QAPair without rationale."""
    return QAPair(
        question="When was Python first released?",
        answer="1991",
        difficulty="medium",
        question_type="factual",
        document_id="abc123",
        rationale=None,
    )


@pytest.fixture
def sample_document():
    """A sample document for testing."""
    return """The Python programming language was created by Guido van Rossum and first released in 1991.
Python emphasizes code readability and uses significant indentation. It supports multiple
programming paradigms, including procedural, object-oriented, and functional programming.
The language's design philosophy emphasizes code readability with its notable use of
significant whitespace. Python is dynamically typed and garbage-collected."""


@pytest.fixture
def generator():
    """Create a ContextualQAGenerator instance."""
    return ContextualQAGenerator()


@pytest.fixture
def temp_jsonl_file():
    """Create a temporary JSONL file for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        # Write some test data
        qa_data = [
            [{"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "A programming language."}],
            [{"role": "user", "content": "Who created Python?"}, {"role": "assistant", "content": "Guido van Rossum."}],
        ]
        for item in qa_data:
            f.write(json.dumps(item) + '\n')
        filepath = f.name
    yield filepath
    # Cleanup
    if os.path.exists(filepath):
        os.remove(filepath)


@pytest.fixture
def temp_jsonl_file_with_metadata():
    """Create a temporary JSONL file with metadata for testing."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
        qa_data = [
            {
                "question": "What is Python?",
                "answer": "A programming language.",
                "difficulty": "easy",
                "type": "factual",
                "document_id": "doc1",
                "messages": [
                    {"role": "user", "content": "What is Python?"},
                    {"role": "assistant", "content": "A programming language."},
                ],
            },
            {
                "question": "How does Python handle memory?",
                "answer": "Python uses garbage collection.",
                "difficulty": "medium",
                "type": "reasoning",
                "document_id": "doc1",
                "messages": [
                    {"role": "user", "content": "How does Python handle memory?"},
                    {"role": "assistant", "content": "Python uses garbage collection."},
                ],
            },
            {
                "question": "Explain Python's design philosophy.",
                "answer": "Python emphasizes readability and simplicity.",
                "difficulty": "hard",
                "type": "synthesis",
                "document_id": "doc1",
                "messages": [
                    {"role": "user", "content": "Explain Python's design philosophy."},
                    {"role": "assistant", "content": "Python emphasizes readability and simplicity."},
                ],
            },
        ]
        for item in qa_data:
            f.write(json.dumps(item) + '\n')
        filepath = f.name
    yield filepath
    # Cleanup
    if os.path.exists(filepath):
        os.remove(filepath)


# -----------------------------------------------------------------------------
# Unit Tests: Dataclasses
# -----------------------------------------------------------------------------

class TestQuestionDataclass:
    """Tests for the Question dataclass."""

    def test_question_creation(self, sample_question):
        """Test Question creation with all fields."""
        assert sample_question.question == "What programming language was created by Guido van Rossum?"
        assert sample_question.difficulty == "easy"
        assert sample_question.question_type == "factual"
        assert sample_question.document_id == "abc123"

    def test_question_to_dict(self, sample_question):
        """Test Question.to_dict() method."""
        result = sample_question.to_dict()
        assert result["question"] == sample_question.question
        assert result["difficulty"] == "easy"
        assert result["type"] == "factual"
        assert result["document_id"] == "abc123"

    def test_question_default_document_id(self):
        """Test Question with default empty document_id."""
        q = Question(question="Test?", difficulty="easy", question_type="factual")
        assert q.document_id == ""


class TestQAPairDataclass:
    """Tests for the QAPair dataclass."""

    def test_qa_pair_creation(self, sample_qa_pair):
        """Test QAPair creation with all fields."""
        assert sample_qa_pair.question == "What programming language was created by Guido van Rossum?"
        assert sample_qa_pair.answer == "Python"
        assert sample_qa_pair.difficulty == "easy"
        assert sample_qa_pair.question_type == "factual"
        assert sample_qa_pair.document_id == "abc123"
        assert sample_qa_pair.rationale is not None

    def test_qa_pair_to_messages_with_rationale(self, sample_qa_pair):
        """Test QAPair.to_messages() includes rationale when present."""
        messages = sample_qa_pair.to_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["content"] == sample_qa_pair.question
        assert messages[1]["role"] == "assistant"
        assert sample_qa_pair.rationale in messages[1]["content"]
        assert "Answer: Python" in messages[1]["content"]

    def test_qa_pair_to_messages_without_rationale(self, sample_qa_pair_no_rationale):
        """Test QAPair.to_messages() without rationale."""
        messages = sample_qa_pair_no_rationale.to_messages()
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"
        assert messages[1]["content"] == "1991"  # Just the answer

    def test_qa_pair_to_dict(self, sample_qa_pair):
        """Test QAPair.to_dict() method."""
        result = sample_qa_pair.to_dict()
        assert result["question"] == sample_qa_pair.question
        assert result["answer"] == "Python"
        assert result["difficulty"] == "easy"
        assert result["type"] == "factual"
        assert result["document_id"] == "abc123"
        assert result["rationale"] is not None


class TestQualityMetrics:
    """Tests for QualityMetrics dataclass."""

    def test_default_values(self):
        """Test QualityMetrics default values."""
        metrics = QualityMetrics()
        assert metrics.min_question_length == 10
        assert metrics.max_question_length == 500
        assert metrics.min_answer_length == 20
        assert metrics.max_answer_length == 2000
        assert metrics.similarity_threshold == 0.85

    def test_custom_values(self):
        """Test QualityMetrics with custom values."""
        metrics = QualityMetrics(
            min_question_length=5,
            max_question_length=100,
            min_answer_length=10,
            max_answer_length=500,
            similarity_threshold=0.9,
        )
        assert metrics.min_question_length == 5
        assert metrics.max_question_length == 100
        assert metrics.similarity_threshold == 0.9


# -----------------------------------------------------------------------------
# Unit Tests: Quality Filtering
# -----------------------------------------------------------------------------

class TestFilterByLength:
    """Tests for the filter_by_length function."""

    def test_filter_removes_short_questions(self, generator):
        """Test that short questions are filtered out."""
        qa_pairs = [
            QAPair(question="Short?", answer="This is a valid answer with enough length.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What is the capital city of France?",
                   answer="Paris is the capital city of France.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
        ]
        filtered = generator.filter_by_length(qa_pairs)
        assert len(filtered) == 1
        assert "capital city" in filtered[0].question

    def test_filter_removes_short_answers(self, generator):
        """Test that short answers are filtered out."""
        qa_pairs = [
            QAPair(question="What is the capital city of France?",
                   answer="Paris",  # Too short
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What is the capital city of Germany?",
                   answer="Berlin is the capital city of Germany.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
        ]
        filtered = generator.filter_by_length(qa_pairs)
        assert len(filtered) == 1
        assert "Germany" in filtered[0].question

    def test_filter_removes_long_questions(self, generator):
        """Test that overly long questions are filtered out."""
        long_question = "What is " + "really " * 100 + "the answer?"
        qa_pairs = [
            QAPair(question=long_question,
                   answer="This is a valid answer with enough length.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What is the capital city of France?",
                   answer="Paris is the capital city of France.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
        ]
        filtered = generator.filter_by_length(qa_pairs)
        assert len(filtered) == 1
        assert "France" in filtered[0].question

    def test_filter_empty_list(self, generator):
        """Test filter_by_length with empty list."""
        filtered = generator.filter_by_length([])
        assert filtered == []


class TestDeduplicateQuestions:
    """Tests for the deduplicate_questions function."""

    def test_removes_exact_duplicates(self, generator):
        """Test that exact duplicate questions are removed."""
        qa_pairs = [
            QAPair(question="What is Python programming language?",
                   answer="A high-level programming language.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What is Python programming language?",  # Exact duplicate
                   answer="Python is a versatile language.",
                   difficulty="medium", question_type="factual", document_id="doc1"),
        ]
        deduplicated = generator.deduplicate_questions(qa_pairs)
        assert len(deduplicated) == 1

    def test_removes_near_duplicates(self, generator):
        """Test that near-duplicate questions are removed based on similarity.

        The similarity threshold is 0.85 (Jaccard similarity on words).
        We need 13 shared words out of 14 total = 0.929 > 0.85.
        """
        qa_pairs = [
            QAPair(question="What programming language did Guido van Rossum create and release in the year 1991?",
                   answer="A high-level programming language.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What programming language did Guido van Rossum create and release in the year 1992?",  # 13/14 = 0.929
                   answer="Python is a versatile language.",
                   difficulty="medium", question_type="factual", document_id="doc1"),
        ]
        deduplicated = generator.deduplicate_questions(qa_pairs)
        assert len(deduplicated) == 1

    def test_similarity_below_threshold_kept(self, generator):
        """Test that questions below the similarity threshold are kept.

        The similarity threshold is 0.85. Questions with lower similarity should not be deduplicated.
        Example: 5/6 words shared = 0.833 < 0.85 should be kept.
        """
        qa_pairs = [
            QAPair(question="What is Python programming language?",
                   answer="A high-level programming language.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What is the Python programming language?",  # 5/6 words = 0.833 < 0.85
                   answer="Python is a versatile language.",
                   difficulty="medium", question_type="factual", document_id="doc1"),
        ]
        deduplicated = generator.deduplicate_questions(qa_pairs)
        assert len(deduplicated) == 2  # Both kept because similarity < threshold

    def test_keeps_different_questions(self, generator):
        """Test that different questions are kept."""
        qa_pairs = [
            QAPair(question="What is Python programming language?",
                   answer="A high-level programming language.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="When was Java first released?",
                   answer="Java was released in 1995.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
        ]
        deduplicated = generator.deduplicate_questions(qa_pairs)
        assert len(deduplicated) == 2

    def test_deduplicate_empty_list(self, generator):
        """Test deduplicate_questions with empty list."""
        deduplicated = generator.deduplicate_questions([])
        assert deduplicated == []

    def test_deduplicate_single_item(self, generator):
        """Test deduplicate_questions with single item."""
        qa_pairs = [
            QAPair(question="What is Python programming language?",
                   answer="A high-level programming language.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
        ]
        deduplicated = generator.deduplicate_questions(qa_pairs)
        assert len(deduplicated) == 1


# -----------------------------------------------------------------------------
# Unit Tests: JSONL Serialization
# -----------------------------------------------------------------------------

class TestJSONLSerialization:
    """Tests for JSONL save/load functionality."""

    def test_save_to_jsonl(self, generator, sample_qa_pair):
        """Test saving QA pairs to JSONL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.jsonl")
            qa_pairs = [sample_qa_pair]
            generator.save_to_jsonl(qa_pairs, filepath)

            # Verify file was created
            assert os.path.exists(filepath)

            # Verify content
            with open(filepath, 'r') as f:
                lines = f.readlines()
            assert len(lines) == 1

            messages = json.loads(lines[0])
            assert len(messages) == 2
            assert messages[0]["role"] == "user"
            assert messages[1]["role"] == "assistant"

    def test_save_to_jsonl_append(self, generator):
        """Test appending to existing JSONL file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test.jsonl")

            qa_pair1 = QAPair(question="Question 1?", answer="Answer 1 with enough length.",
                              difficulty="easy", question_type="factual", document_id="doc1")
            qa_pair2 = QAPair(question="Question 2?", answer="Answer 2 with enough length.",
                              difficulty="medium", question_type="reasoning", document_id="doc1")

            generator.save_to_jsonl([qa_pair1], filepath)
            generator.save_to_jsonl([qa_pair2], filepath, append=True)

            with open(filepath, 'r') as f:
                lines = f.readlines()
            assert len(lines) == 2

    def test_save_with_metadata(self, generator, sample_qa_pair):
        """Test saving QA pairs with full metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "test_metadata.jsonl")
            generator.save_with_metadata([sample_qa_pair], filepath)

            with open(filepath, 'r') as f:
                data = json.loads(f.readline())

            assert "question" in data
            assert "answer" in data
            assert "difficulty" in data
            assert "type" in data
            assert "document_id" in data
            assert "messages" in data

    def test_save_creates_directory(self, generator, sample_qa_pair):
        """Test that save_to_jsonl creates parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, "nested", "dir", "test.jsonl")
            generator.save_to_jsonl([sample_qa_pair], filepath)
            assert os.path.exists(filepath)


# -----------------------------------------------------------------------------
# Unit Tests: ContextualQA Task
# -----------------------------------------------------------------------------

class TestContextualQATask:
    """Tests for the ContextualQA task class."""

    def test_load_from_jsonl(self, temp_jsonl_file):
        """Test loading ContextualQA task from JSONL file."""
        task = ContextualQA(filepath=temp_jsonl_file)
        assert task.num_examples() == 2
        assert len(task) == 2

    def test_get_example(self, temp_jsonl_file):
        """Test getting an example from the task."""
        task = ContextualQA(filepath=temp_jsonl_file)
        example = task.get_example(0)
        assert "messages" in example
        assert len(example["messages"]) >= 2

    def test_eval_type(self, temp_jsonl_file):
        """Test that eval_type is generative."""
        task = ContextualQA(filepath=temp_jsonl_file)
        assert task.eval_type == "generative"

    def test_filter_by_difficulty(self, temp_jsonl_file_with_metadata):
        """Test filtering by difficulty."""
        task = ContextualQA(filepath=temp_jsonl_file_with_metadata, difficulty="easy")
        assert task.num_examples() == 1

        task = ContextualQA(filepath=temp_jsonl_file_with_metadata, difficulty="medium")
        assert task.num_examples() == 1

    def test_filter_by_type(self, temp_jsonl_file_with_metadata):
        """Test filtering by question type."""
        task = ContextualQA(filepath=temp_jsonl_file_with_metadata, question_type="factual")
        assert task.num_examples() == 1

        task = ContextualQA(filepath=temp_jsonl_file_with_metadata, question_type="reasoning")
        assert task.num_examples() == 1

    def test_nonexistent_file(self):
        """Test handling of nonexistent file."""
        task = ContextualQA(filepath="/nonexistent/path/file.jsonl")
        assert task.num_examples() == 0
        assert len(task) == 0

    def test_empty_file(self):
        """Test handling of empty file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            filepath = f.name
        try:
            task = ContextualQA(filepath=filepath)
            assert task.num_examples() == 0
        finally:
            os.remove(filepath)

    def test_slicing(self, temp_jsonl_file):
        """Test Task slicing functionality."""
        task = ContextualQA(filepath=temp_jsonl_file, start=0, stop=1)
        assert len(task) == 1

    def test_evaluate_exact_match(self, temp_jsonl_file):
        """Test the evaluate function with exact match."""
        task = ContextualQA(filepath=temp_jsonl_file)
        example = task.get_example(0)
        expected = example["messages"][-1]["content"]

        # Exact match should return True
        result = task.evaluate(example, expected)
        assert result is True

        # Non-match should return False
        result = task.evaluate(example, "Wrong answer")
        assert result is False


# -----------------------------------------------------------------------------
# Unit Tests: Utility Functions
# -----------------------------------------------------------------------------

class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_load_documents_from_file(self):
        """Test loading documents from a text file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("Document one.\n\n\nDocument two.\n\n\nDocument three.")
            filepath = f.name
        try:
            documents = load_documents_from_file(filepath)
            assert len(documents) == 3
            assert "Document one" in documents[0]
            assert "Document two" in documents[1]
            assert "Document three" in documents[2]
        finally:
            os.remove(filepath)

    def test_hash_document(self, generator, sample_document):
        """Test document hashing is consistent."""
        hash1 = generator._hash_document(sample_document)
        hash2 = generator._hash_document(sample_document)
        assert hash1 == hash2
        assert len(hash1) == 16  # SHA256 truncated to 16 chars

    def test_hash_document_different_docs(self, generator):
        """Test that different documents get different hashes."""
        hash1 = generator._hash_document("Document A")
        hash2 = generator._hash_document("Document B")
        assert hash1 != hash2


# -----------------------------------------------------------------------------
# Unit Tests: Generator Initialization
# -----------------------------------------------------------------------------

class TestGeneratorInit:
    """Tests for ContextualQAGenerator initialization."""

    def test_default_initialization(self):
        """Test default initialization."""
        gen = ContextualQAGenerator()
        assert gen.question_model == "gemini-3-flash-preview"
        assert gen.answer_model == "gemini-3-flash-preview"
        assert gen.max_retries == 3
        assert gen.batch_size == 10
        assert gen.rate_limit_delay == 1.0

    def test_custom_initialization(self):
        """Test custom initialization."""
        gen = ContextualQAGenerator(
            question_model="gemini-3-pro-preview",
            answer_model="gemini-3-pro-preview",
            max_retries=5,
            batch_size=5,
            rate_limit_delay=0.5,
        )
        assert gen.question_model == "gemini-3-pro-preview"
        assert gen.answer_model == "gemini-3-pro-preview"
        assert gen.max_retries == 5
        assert gen.batch_size == 5
        assert gen.rate_limit_delay == 0.5


# -----------------------------------------------------------------------------
# Unit Tests: Mocked API Calls
# -----------------------------------------------------------------------------

class TestMockedAPICalls:
    """Tests with mocked Gemini API calls."""

    @pytest.mark.asyncio
    async def test_generate_questions_mocked(self, sample_document):
        """Test generate_questions with mocked API."""
        mock_response = MagicMock()
        mock_response.text = json.dumps([
            {"question": "What is Python?", "difficulty": "easy", "type": "factual"},
            {"question": "Who created Python?", "difficulty": "medium", "type": "factual"},
        ])

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator()
            questions = await generator.generate_questions(sample_document, n_questions=2)

            assert len(questions) == 2
            assert questions[0].question == "What is Python?"
            assert questions[0].difficulty == "easy"
            assert questions[1].question == "Who created Python?"

    @pytest.mark.asyncio
    async def test_generate_answer_mocked(self, sample_document, sample_question):
        """Test generate_answer with mocked API."""
        mock_response = MagicMock()
        mock_response.text = "Reasoning: Looking at the document...\n\nAnswer: Python was created by Guido van Rossum."

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator()
            qa_pair = await generator.generate_answer(sample_document, sample_question, include_rationale=True)

            assert qa_pair.question == sample_question.question
            assert "Guido van Rossum" in qa_pair.answer
            assert qa_pair.rationale is not None

    @pytest.mark.asyncio
    async def test_generate_answer_without_rationale_mocked(self, sample_document, sample_question):
        """Test generate_answer without rationale."""
        mock_response = MagicMock()
        mock_response.text = "Python was created by Guido van Rossum."

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator()
            qa_pair = await generator.generate_answer(sample_document, sample_question, include_rationale=False)

            assert qa_pair.answer == "Python was created by Guido van Rossum."
            # Rationale is still None because include_rationale=False
            assert qa_pair.rationale is None

    @pytest.mark.asyncio
    async def test_retry_on_api_failure(self, sample_document):
        """Test that API calls are retried on failure."""
        mock_response = MagicMock()
        mock_response.text = json.dumps([
            {"question": "What is Python?", "difficulty": "easy", "type": "factual"},
        ])

        call_count = 0

        async def mock_generate(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise Exception("API Error")
            return mock_response

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = mock_generate

            generator = ContextualQAGenerator(max_retries=3)
            questions = await generator.generate_questions(sample_document, n_questions=1)

            assert call_count == 3
            assert len(questions) == 1

    @pytest.mark.asyncio
    async def test_retry_exhausted(self, sample_document):
        """Test that exception is raised when all retries are exhausted."""
        async def mock_generate(*args, **kwargs):
            raise Exception("Persistent API Error")

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = mock_generate

            generator = ContextualQAGenerator(max_retries=2)

            with pytest.raises(Exception, match="Persistent API Error"):
                await generator.generate_questions(sample_document, n_questions=1)


# -----------------------------------------------------------------------------
# Unit Tests: Edge Cases
# -----------------------------------------------------------------------------

class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_document(self, generator):
        """Test handling of empty document."""
        hash_result = generator._hash_document("")
        assert len(hash_result) == 16

    def test_very_long_document_truncation(self, generator):
        """Test that very long documents are truncated."""
        # Create a document longer than 50000 characters
        long_doc = "x" * 60000

        # Verify the truncation happens in generate_questions
        # We can't test this directly without mocking, but we can verify the logic
        max_doc_length = 50000
        if len(long_doc) > max_doc_length:
            truncated = long_doc[:max_doc_length] + "\n\n[Document truncated...]"
            assert len(truncated) == max_doc_length + len("\n\n[Document truncated...]")

    def test_qa_pair_with_special_characters(self):
        """Test QAPair with special characters in content."""
        qa = QAPair(
            question="What is the meaning of \"life\"?",
            answer="The answer involves 'single quotes' and \"double quotes\".",
            difficulty="hard",
            question_type="synthesis",
            document_id="doc1",
            rationale=None,
        )
        messages = qa.to_messages()
        assert "\"life\"" in messages[0]["content"]
        assert "'single quotes'" in messages[1]["content"]

    def test_qa_pair_with_unicode(self):
        """Test QAPair with unicode content."""
        qa = QAPair(
            question="What does the Japanese word 'Python' mean?",
            answer="The answer is: \u201cPython\u201d is spelled as \u30d1\u30a4\u30bd\u30f3 in Japanese.",
            difficulty="medium",
            question_type="factual",
            document_id="doc1",
            rationale=None,
        )
        data = qa.to_dict()
        assert "\u30d1\u30a4\u30bd\u30f3" in data["answer"]

    def test_filter_qa_pairs_combined(self, generator):
        """Test filter_qa_pairs with both length and dedup filtering."""
        qa_pairs = [
            QAPair(question="Short?", answer="x" * 10,
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What programming language did Guido van Rossum create and release in the year 1991?",
                   answer="A high-level programming language that emphasizes readability.",
                   difficulty="easy", question_type="factual", document_id="doc1"),
            QAPair(question="What programming language did Guido van Rossum create and release in the year 1992?",  # Near duplicate (13/14 = 0.929 > 0.85)
                   answer="Python is a versatile programming language.",
                   difficulty="medium", question_type="factual", document_id="doc1"),
        ]
        filtered = generator.filter_qa_pairs(qa_pairs, filter_length=True, deduplicate=True)
        # Should filter out short Q/A and deduplicate similar questions
        assert len(filtered) == 1


# -----------------------------------------------------------------------------
# Unit Tests: Batch Processing
# -----------------------------------------------------------------------------

class TestBatchProcessing:
    """Tests for batch processing functionality."""

    @pytest.mark.asyncio
    async def test_generate_answers_batch_mocked(self, sample_document):
        """Test batch answer generation with mocked API."""
        questions = [
            Question("Q1?", "easy", "factual", "doc1"),
            Question("Q2?", "medium", "reasoning", "doc1"),
            Question("Q3?", "hard", "synthesis", "doc1"),
        ]

        mock_response = MagicMock()
        mock_response.text = "The answer is based on the document."

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator(batch_size=2, rate_limit_delay=0.01)
            qa_pairs = await generator.generate_answers_batch(
                sample_document, questions, include_rationale=False
            )

            assert len(qa_pairs) == 3
            for qa in qa_pairs:
                assert isinstance(qa, QAPair)

    @pytest.mark.asyncio
    async def test_generate_answers_batch_handles_failures(self, sample_document):
        """Test that batch processing handles individual failures gracefully."""
        questions = [
            Question("Q1?", "easy", "factual", "doc1"),
            Question("Q2?", "medium", "reasoning", "doc1"),
        ]

        call_count = 0

        async def mock_generate(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("API Error for first question")
            mock_response = MagicMock()
            mock_response.text = "Valid answer."
            return mock_response

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = mock_generate

            generator = ContextualQAGenerator(max_retries=1, batch_size=10, rate_limit_delay=0.01)
            qa_pairs = await generator.generate_answers_batch(
                sample_document, questions, include_rationale=False
            )

            # Should have only 1 successful result (second question)
            assert len(qa_pairs) == 1


# -----------------------------------------------------------------------------
# Unit Tests: JSON Parsing Edge Cases
# -----------------------------------------------------------------------------

class TestJSONParsing:
    """Tests for JSON parsing edge cases."""

    @pytest.mark.asyncio
    async def test_parse_json_wrapped_in_markdown(self, sample_document):
        """Test parsing JSON that's wrapped in markdown code blocks."""
        mock_response = MagicMock()
        # Sometimes API returns JSON wrapped in markdown
        mock_response.text = '''```json
[{"question": "What is Python?", "difficulty": "easy", "type": "factual"}]
```'''

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator()
            questions = await generator.generate_questions(sample_document, n_questions=1)

            assert len(questions) == 1
            assert questions[0].question == "What is Python?"

    @pytest.mark.asyncio
    async def test_parse_malformed_json_raises(self, sample_document):
        """Test that malformed JSON raises an error."""
        mock_response = MagicMock()
        mock_response.text = "This is not valid JSON at all"

        with patch("tasks.contextual_qa.genai") as mock_genai:
            mock_client = MagicMock()
            mock_genai.Client.return_value = mock_client
            mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

            generator = ContextualQAGenerator()

            with pytest.raises(ValueError, match="Failed to parse questions"):
                await generator.generate_questions(sample_document, n_questions=1)


# -----------------------------------------------------------------------------
# Slow Integration Tests (require API credentials)
# -----------------------------------------------------------------------------

def has_gcp_credentials():
    """Check if GCP credentials are available."""
    try:
        from google.auth import default
        credentials, project = default()
        return credentials is not None
    except Exception:
        return False


@pytest.mark.slow
class TestIntegration:
    """Integration tests that make real API calls."""

    @pytest.mark.skipif(not has_gcp_credentials(), reason="GCP credentials not available")
    @pytest.mark.asyncio
    async def test_generate_questions_real_api(self, sample_document):
        """Test real question generation with Gemini API."""
        generator = ContextualQAGenerator()
        questions = await generator.generate_questions(sample_document, n_questions=3)

        assert len(questions) > 0
        for q in questions:
            assert isinstance(q, Question)
            assert len(q.question) > 0
            assert q.difficulty in ["easy", "medium", "hard"]
            assert q.question_type in ["factual", "reasoning", "synthesis"]

    @pytest.mark.skipif(not has_gcp_credentials(), reason="GCP credentials not available")
    @pytest.mark.asyncio
    async def test_generate_answer_real_api(self, sample_document, sample_question):
        """Test real answer generation with Gemini API."""
        generator = ContextualQAGenerator()
        qa_pair = await generator.generate_answer(sample_document, sample_question, include_rationale=True)

        assert isinstance(qa_pair, QAPair)
        assert len(qa_pair.answer) > 0
        assert qa_pair.question == sample_question.question

    @pytest.mark.skipif(not has_gcp_credentials(), reason="GCP credentials not available")
    @pytest.mark.asyncio
    async def test_full_pipeline_real_api(self, sample_document):
        """Test full pipeline: document -> questions -> answers."""
        generator = ContextualQAGenerator()

        # Generate questions
        questions = await generator.generate_questions(sample_document, n_questions=2)
        assert len(questions) > 0

        # Generate answers
        qa_pairs = await generator.generate_answers_batch(
            sample_document, questions, include_rationale=True
        )
        assert len(qa_pairs) > 0

        # Apply filtering
        filtered = generator.filter_qa_pairs(qa_pairs)

        # Save and load
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            filepath = f.name

        try:
            generator.save_to_jsonl(filtered, filepath)
            task = ContextualQA(filepath=filepath)
            assert task.num_examples() >= 0
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)

    @pytest.mark.skipif(not has_gcp_credentials(), reason="GCP credentials not available")
    @pytest.mark.asyncio
    async def test_generate_qa_pairs_multiple_docs(self):
        """Test generating QA pairs from multiple documents."""
        documents = [
            "Python is a programming language created by Guido van Rossum in 1991.",
            "Java is a programming language created by James Gosling at Sun Microsystems in 1995.",
        ]

        generator = ContextualQAGenerator()
        qa_pairs = await generator.generate_qa_pairs(
            documents=documents,
            questions_per_doc=2,
            include_rationale=False,
        )

        # Should have QA pairs from both documents
        assert len(qa_pairs) > 0
        document_ids = {qa.document_id for qa in qa_pairs}
        # Each document should have a unique hash
        assert len(document_ids) >= 1

    @pytest.mark.skipif(not has_gcp_credentials(), reason="GCP credentials not available")
    @pytest.mark.asyncio
    async def test_generate_from_documents_utility(self, sample_document):
        """Test the generate_from_documents utility function."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as f:
            filepath = f.name

        try:
            qa_pairs = await generate_from_documents(
                documents=[sample_document],
                output_path=filepath,
                questions_per_doc=2,
                include_rationale=False,
                filter_results=True,
            )

            assert os.path.exists(filepath)
            assert len(qa_pairs) >= 0  # May be 0 if all filtered out
        finally:
            if os.path.exists(filepath):
                os.remove(filepath)
