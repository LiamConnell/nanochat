"""
Contextual QA generation for knowledge distillation.

This module generates question-answer pairs from documents using Gemini API,
enabling "contextual distillation" - training a student model to answer
questions about documents without needing the document context at inference time.

The teacher (Gemini) generates answers with full document context,
and the student (nanochat) learns to answer without context.

Usage:
    # Generate QA pairs from documents
    generator = ContextualQAGenerator()
    qa_pairs = await generator.generate_qa_pairs(
        documents=["Document text..."],
        questions_per_doc=10,
        include_rationale=True,
    )

    # Save to JSONL for training
    generator.save_to_jsonl(qa_pairs, "data/contextual_qa.jsonl")

    # Load as a Task for training
    from tasks.customjson import CustomJSON
    task = CustomJSON(filepath="data/contextual_qa.jsonl")
"""

import asyncio
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from typing import Optional

from google import genai
from google.genai import types

from tasks.common import Task


# -----------------------------------------------------------------------------
# Data structures
# -----------------------------------------------------------------------------

@dataclass
class Question:
    """A generated question about a document."""
    question: str
    difficulty: str  # easy, medium, hard
    question_type: str  # factual, reasoning, synthesis
    document_id: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "difficulty": self.difficulty,
            "type": self.question_type,
            "document_id": self.document_id,
        }


@dataclass
class QAPair:
    """A question-answer pair with metadata."""
    question: str
    answer: str
    difficulty: str
    question_type: str
    document_id: str
    rationale: Optional[str] = None

    def to_messages(self) -> list[dict]:
        """Convert to message format compatible with CustomJSON."""
        # If rationale exists, include it in the answer
        if self.rationale:
            answer_content = f"{self.rationale}\n\nAnswer: {self.answer}"
        else:
            answer_content = self.answer

        return [
            {"role": "user", "content": self.question},
            {"role": "assistant", "content": answer_content},
        ]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "difficulty": self.difficulty,
            "type": self.question_type,
            "document_id": self.document_id,
            "rationale": self.rationale,
        }


@dataclass
class QualityMetrics:
    """Quality metrics for filtering."""
    min_question_length: int = 10
    max_question_length: int = 500
    min_answer_length: int = 20
    max_answer_length: int = 2000
    similarity_threshold: float = 0.85  # For deduplication


# -----------------------------------------------------------------------------
# Structured output schemas for Gemini
# -----------------------------------------------------------------------------

QUESTION_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "question": types.Schema(type=types.Type.STRING),
            "difficulty": types.Schema(
                type=types.Type.STRING,
                enum=["easy", "medium", "hard"]
            ),
            "type": types.Schema(
                type=types.Type.STRING,
                enum=["factual", "reasoning", "synthesis"]
            ),
        },
        required=["question", "difficulty", "type"],
    ),
)


# -----------------------------------------------------------------------------
# Main generator class
# -----------------------------------------------------------------------------

class ContextualQAGenerator:
    """
    Generate QA pairs from documents using Gemini API for contextual distillation.

    Uses Gemini Flash for question generation (fast, cheap) and optionally
    Gemini Pro for high-quality answer generation.

    Args:
        question_model: Model for question generation (default: gemini-3-flash-preview)
        answer_model: Model for answer generation (default: gemini-3-flash-preview)
        max_retries: Maximum retries for API calls
        batch_size: Batch size for parallel API calls
        rate_limit_delay: Delay between batches in seconds
    """

    def __init__(
        self,
        question_model: str = "gemini-3-flash-preview",
        answer_model: str = "gemini-3-flash-preview",
        max_retries: int = 3,
        batch_size: int = 10,
        rate_limit_delay: float = 1.0,
    ):
        # Use application default credentials with global region for preview models
        self.client = genai.Client(vertexai=True, location="global")
        self.question_model = question_model
        self.answer_model = answer_model
        self.max_retries = max_retries
        self.batch_size = batch_size
        self.rate_limit_delay = rate_limit_delay
        self.quality_metrics = QualityMetrics()

    def _hash_document(self, document: str) -> str:
        """Generate a stable document ID from content hash."""
        return hashlib.sha256(document.encode()).hexdigest()[:16]

    async def _retry_api_call(self, coro_func, *args, **kwargs):
        """Retry an API call with exponential backoff."""
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await coro_func(*args, **kwargs)
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
        raise last_error

    async def generate_questions(
        self,
        document: str,
        n_questions: int = 10,
        document_id: Optional[str] = None,
    ) -> list[Question]:
        """
        Generate diverse questions about document content.

        Args:
            document: The source document text
            n_questions: Number of questions to generate
            document_id: Optional document ID (will hash if not provided)

        Returns:
            List of Question objects
        """
        if document_id is None:
            document_id = self._hash_document(document)

        # Truncate very long documents to avoid token limits
        max_doc_length = 50000  # ~12.5K tokens
        if len(document) > max_doc_length:
            document = document[:max_doc_length] + "\n\n[Document truncated...]"

        prompt = f"""Given this document, generate {n_questions} diverse questions that:
1. Require knowledge from the document to answer correctly
2. Cover different aspects: factual recall, reasoning/inference, and synthesis/summarization
3. Vary in difficulty from easy to hard
4. Are clear and unambiguous
5. Can be answered without seeing the document (i.e., the question makes sense on its own)

Document:
{document}

Generate exactly {n_questions} questions. Include a mix of:
- Factual questions (direct recall of information)
- Reasoning questions (require inference or logical deduction)
- Synthesis questions (require combining multiple pieces of information)

Each question should have a difficulty level (easy, medium, hard) and type (factual, reasoning, synthesis)."""

        async def make_request():
            response = await self.client.aio.models.generate_content(
                model=self.question_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=QUESTION_SCHEMA,
                    temperature=0.7,  # Some creativity in question variety
                ),
            )
            return response

        response = await self._retry_api_call(make_request)

        # Parse response
        try:
            questions_data = json.loads(response.text)
        except json.JSONDecodeError:
            # Try to extract JSON from response if it's wrapped in markdown
            match = re.search(r'\[.*\]', response.text, re.DOTALL)
            if match:
                questions_data = json.loads(match.group())
            else:
                raise ValueError(f"Failed to parse questions from response: {response.text[:200]}")

        # Convert to Question objects
        questions = []
        for q_data in questions_data:
            questions.append(Question(
                question=q_data["question"],
                difficulty=q_data.get("difficulty", "medium"),
                question_type=q_data.get("type", "factual"),
                document_id=document_id,
            ))

        return questions

    async def generate_answer(
        self,
        document: str,
        question: Question,
        include_rationale: bool = True,
    ) -> QAPair:
        """
        Generate a teacher answer for a question with full document context.

        Args:
            document: The source document
            question: The question to answer
            include_rationale: Whether to include chain-of-thought reasoning

        Returns:
            QAPair with the generated answer
        """
        if include_rationale:
            prompt = f"""Document:
{document}

Question: {question.question}

Think step by step about this question. First, identify the relevant information in the document.
Then, reason through the answer. Finally, provide a clear, concise answer.

Format your response as:
Reasoning: [Your step-by-step reasoning here]

Answer: [Your final answer here]"""
        else:
            prompt = f"""Document:
{document}

Question: {question.question}

Provide a clear, accurate answer based on the information in the document."""

        async def make_request():
            response = await self.client.aio.models.generate_content(
                model=self.answer_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.3,  # More deterministic answers
                    max_output_tokens=1024,
                ),
            )
            return response

        response = await self._retry_api_call(make_request)
        answer_text = response.text.strip()

        # Parse out rationale and answer if present
        rationale = None
        answer = answer_text

        if include_rationale and "Answer:" in answer_text:
            parts = answer_text.split("Answer:", 1)
            rationale = parts[0].replace("Reasoning:", "").strip()
            answer = parts[1].strip()

        return QAPair(
            question=question.question,
            answer=answer,
            difficulty=question.difficulty,
            question_type=question.question_type,
            document_id=question.document_id,
            rationale=rationale,
        )

    async def generate_answers_batch(
        self,
        document: str,
        questions: list[Question],
        include_rationale: bool = True,
    ) -> list[QAPair]:
        """
        Generate answers for multiple questions in batches.

        Args:
            document: The source document
            questions: List of questions to answer
            include_rationale: Whether to include chain-of-thought reasoning

        Returns:
            List of QAPair objects
        """
        results = []

        for i in range(0, len(questions), self.batch_size):
            batch = questions[i:i + self.batch_size]

            # Process batch in parallel
            tasks = [
                self.generate_answer(document, q, include_rationale)
                for q in batch
            ]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            # Filter out failures
            for result in batch_results:
                if isinstance(result, QAPair):
                    results.append(result)
                elif isinstance(result, Exception):
                    print(f"Warning: Failed to generate answer: {result}")

            # Rate limiting between batches
            if i + self.batch_size < len(questions):
                await asyncio.sleep(self.rate_limit_delay)

        return results

    async def generate_qa_pairs(
        self,
        documents: list[str],
        questions_per_doc: int = 10,
        include_rationale: bool = True,
        document_ids: Optional[list[str]] = None,
    ) -> list[QAPair]:
        """
        Generate QA pairs for multiple documents.

        Args:
            documents: List of document texts
            questions_per_doc: Number of questions to generate per document
            include_rationale: Whether to include chain-of-thought reasoning
            document_ids: Optional list of document IDs

        Returns:
            List of QAPair objects
        """
        all_qa_pairs = []

        for i, doc in enumerate(documents):
            doc_id = document_ids[i] if document_ids else None

            try:
                # Generate questions
                questions = await self.generate_questions(
                    document=doc,
                    n_questions=questions_per_doc,
                    document_id=doc_id,
                )

                # Generate answers
                qa_pairs = await self.generate_answers_batch(
                    document=doc,
                    questions=questions,
                    include_rationale=include_rationale,
                )

                all_qa_pairs.extend(qa_pairs)

                print(f"Processed document {i + 1}/{len(documents)}: {len(qa_pairs)} QA pairs")

            except Exception as e:
                print(f"Warning: Failed to process document {i}: {e}")

        return all_qa_pairs

    # -------------------------------------------------------------------------
    # Quality filtering
    # -------------------------------------------------------------------------

    def filter_by_length(self, qa_pairs: list[QAPair]) -> list[QAPair]:
        """Filter out QA pairs with questions or answers that are too short/long."""
        filtered = []
        metrics = self.quality_metrics

        for qa in qa_pairs:
            q_len = len(qa.question)
            a_len = len(qa.answer)

            if metrics.min_question_length <= q_len <= metrics.max_question_length:
                if metrics.min_answer_length <= a_len <= metrics.max_answer_length:
                    filtered.append(qa)

        return filtered

    def deduplicate_questions(self, qa_pairs: list[QAPair]) -> list[QAPair]:
        """Remove near-duplicate questions using simple string similarity."""
        if not qa_pairs:
            return []

        deduplicated = [qa_pairs[0]]

        for qa in qa_pairs[1:]:
            is_duplicate = False
            q_lower = qa.question.lower()

            for existing in deduplicated:
                existing_lower = existing.question.lower()

                # Simple Jaccard similarity on words
                q_words = set(q_lower.split())
                existing_words = set(existing_lower.split())

                if not q_words or not existing_words:
                    continue

                intersection = len(q_words & existing_words)
                union = len(q_words | existing_words)
                similarity = intersection / union if union > 0 else 0

                if similarity >= self.quality_metrics.similarity_threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated.append(qa)

        return deduplicated

    async def validate_groundedness(
        self,
        document: str,
        qa_pairs: list[QAPair],
    ) -> list[QAPair]:
        """
        Validate that answers are grounded in the document.

        Uses a separate LLM call to check if the answer can be derived from the document.
        """
        validated = []

        for qa in qa_pairs:
            prompt = f"""Document:
{document[:10000]}

Question: {qa.question}
Answer: {qa.answer}

Is this answer factually correct and grounded in the document?
Answer with just YES or NO."""

            try:
                async def make_request():
                    response = await self.client.aio.models.generate_content(
                        model=self.question_model,  # Use faster model
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.0,
                            max_output_tokens=10,
                        ),
                    )
                    return response

                response = await self._retry_api_call(make_request)

                if "YES" in response.text.upper():
                    validated.append(qa)

            except Exception as e:
                # On error, include the QA pair anyway
                validated.append(qa)

        return validated

    def filter_qa_pairs(
        self,
        qa_pairs: list[QAPair],
        filter_length: bool = True,
        deduplicate: bool = True,
    ) -> list[QAPair]:
        """
        Apply quality filtering to QA pairs.

        Args:
            qa_pairs: List of QA pairs to filter
            filter_length: Whether to filter by length
            deduplicate: Whether to remove duplicates

        Returns:
            Filtered list of QA pairs
        """
        filtered = qa_pairs

        if filter_length:
            before = len(filtered)
            filtered = self.filter_by_length(filtered)
            print(f"Length filter: {before} -> {len(filtered)}")

        if deduplicate:
            before = len(filtered)
            filtered = self.deduplicate_questions(filtered)
            print(f"Deduplication: {before} -> {len(filtered)}")

        return filtered

    # -------------------------------------------------------------------------
    # Serialization
    # -------------------------------------------------------------------------

    def save_to_jsonl(
        self,
        qa_pairs: list[QAPair],
        filepath: str,
        append: bool = False,
    ) -> None:
        """
        Save QA pairs to JSONL format compatible with CustomJSON task.

        Each line is a JSON array of messages:
        [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
        """
        mode = 'a' if append else 'w'

        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)

        with open(filepath, mode, encoding='utf-8') as f:
            for qa in qa_pairs:
                messages = qa.to_messages()
                f.write(json.dumps(messages, ensure_ascii=False) + '\n')

    def save_with_metadata(
        self,
        qa_pairs: list[QAPair],
        filepath: str,
        append: bool = False,
    ) -> None:
        """
        Save QA pairs with full metadata to JSONL.

        Each line contains all metadata including document_id, difficulty, type, etc.
        This format is useful for analysis but requires a custom loader.
        """
        mode = 'a' if append else 'w'

        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)

        with open(filepath, mode, encoding='utf-8') as f:
            for qa in qa_pairs:
                data = qa.to_dict()
                data["messages"] = qa.to_messages()
                f.write(json.dumps(data, ensure_ascii=False) + '\n')


# -----------------------------------------------------------------------------
# Task class for training integration
# -----------------------------------------------------------------------------

class ContextualQA(Task):
    """
    Task wrapper for loading contextual QA data from JSONL files.

    Extends CustomJSON with optional metadata support and built-in
    filtering/sampling by difficulty or question type.

    Args:
        filepath: Path to JSONL file
        difficulty: Filter by difficulty level (easy, medium, hard, or None for all)
        question_type: Filter by type (factual, reasoning, synthesis, or None for all)
    """

    def __init__(
        self,
        filepath: str,
        difficulty: Optional[str] = None,
        question_type: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.filepath = filepath
        self.difficulty_filter = difficulty
        self.type_filter = question_type
        self.conversations = []

        if not os.path.exists(filepath):
            print(f"Warning: File {filepath} does not exist")
            self.length = 0
            return

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                data = json.loads(line)

                # Handle both formats: plain messages list or dict with metadata
                if isinstance(data, list):
                    messages = data
                    metadata = {}
                else:
                    messages = data.get("messages", data)
                    metadata = {k: v for k, v in data.items() if k != "messages"}

                # Apply filters
                if self.difficulty_filter and metadata.get("difficulty") != self.difficulty_filter:
                    continue
                if self.type_filter and metadata.get("type") != self.type_filter:
                    continue

                # Validate conversation structure
                if not isinstance(messages, list) or len(messages) < 2:
                    continue

                self.conversations.append(messages)

        self.length = len(self.conversations)

    @property
    def eval_type(self):
        return 'generative'

    def num_examples(self):
        return self.length

    def get_example(self, index):
        messages = self.conversations[index]
        return {"messages": messages}

    def evaluate(self, conversation, assistant_response):
        """
        Evaluate using simple semantic matching.

        For more sophisticated evaluation (KRS), use the dedicated
        evaluation framework in scripts/eval_distillation.py.
        """
        expected = conversation['messages'][-1]['content']

        # Simple exact match for now
        # TODO: Implement semantic similarity scoring
        return assistant_response.strip() == expected.strip()


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

async def generate_from_documents(
    documents: list[str],
    output_path: str,
    questions_per_doc: int = 10,
    include_rationale: bool = True,
    filter_results: bool = True,
) -> list[QAPair]:
    """
    Convenience function to generate QA pairs from documents and save to file.

    Args:
        documents: List of document texts
        output_path: Path to save JSONL output
        questions_per_doc: Number of questions per document
        include_rationale: Whether to include chain-of-thought
        filter_results: Whether to apply quality filtering

    Returns:
        List of generated QA pairs
    """
    generator = ContextualQAGenerator()

    # Generate QA pairs
    qa_pairs = await generator.generate_qa_pairs(
        documents=documents,
        questions_per_doc=questions_per_doc,
        include_rationale=include_rationale,
    )

    # Apply filtering
    if filter_results:
        qa_pairs = generator.filter_qa_pairs(qa_pairs)

    # Save to file
    generator.save_to_jsonl(qa_pairs, output_path)

    print(f"Saved {len(qa_pairs)} QA pairs to {output_path}")

    return qa_pairs


def load_documents_from_file(filepath: str) -> list[str]:
    """
    Load documents from a text file (one document per line or separated by blank lines).
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Split by double newlines (paragraph-separated documents)
    documents = [doc.strip() for doc in content.split('\n\n\n') if doc.strip()]

    return documents


# -----------------------------------------------------------------------------
# CLI interface
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate QA pairs from documents")
    parser.add_argument("--documents", type=str, help="Path to documents file")
    parser.add_argument("--output", type=str, default="data/contextual_qa.jsonl",
                        help="Output JSONL path")
    parser.add_argument("--questions-per-doc", type=int, default=10,
                        help="Number of questions per document")
    parser.add_argument("--include-rationale", action="store_true",
                        help="Include chain-of-thought rationales")
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip quality filtering")

    args = parser.parse_args()

    if args.documents:
        documents = load_documents_from_file(args.documents)
    else:
        # Demo with sample document
        documents = [
            """The Python programming language was created by Guido van Rossum and first released in 1991.
            Python emphasizes code readability and uses significant indentation. It supports multiple
            programming paradigms, including procedural, object-oriented, and functional programming.
            The language's design philosophy emphasizes code readability with its notable use of
            significant whitespace. Python is dynamically typed and garbage-collected. It supports
            multiple programming paradigms, including structured, object-oriented, and functional
            programming."""
        ]
        print("Using demo document. Pass --documents <path> for your own documents.")

    async def main():
        return await generate_from_documents(
            documents=documents,
            output_path=args.output,
            questions_per_doc=args.questions_per_doc,
            include_rationale=args.include_rationale,
            filter_results=not args.no_filter,
        )

    qa_pairs = asyncio.run(main())
    print(f"\nGenerated {len(qa_pairs)} QA pairs")

    if qa_pairs:
        print("\nExample QA pair:")
        print(f"Q: {qa_pairs[0].question}")
        print(f"A: {qa_pairs[0].answer}")
