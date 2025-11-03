"""
Context Distillation: Bake conversation context into model weights via self-questioning.

This module implements the formal method from plans/context_distillation_def.md:
1. Parse conversation into atomic facts/claims
2. Generate questions covering the content (self-questioning)
3. Collect teacher distributions with context access
4. Train student to match teacher without context access
"""

import re
import json
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

import torch
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Question Generation (Section 2 of the formal method)
# -----------------------------------------------------------------------------

@dataclass
class AtomicItem:
    """An atomic piece of information from the conversation."""
    text: str
    item_type: str  # "fact", "claim", "definition", "procedure", "reference"
    source_message_idx: int
    entities: List[str]  # mentioned entities


class ContentGraph:
    """
    Bipartite graph connecting atomic items to question templates.
    U = atomic items (facts/claims/definitions)
    V = question templates/probes
    E = candidate instantiations
    """

    # Question probe types for diverse coverage
    PROBE_TYPES = {
        "recall": [
            "What {verb} {entity}?",
            "According to the conversation, what {verb} {entity}?",
            "Can you explain {entity}?",
        ],
        "derive": [
            "Why {verb} {entity}?",
            "How does {entity} relate to {entity2}?",
            "What are the implications of {fact}?",
        ],
        "counterfactual": [
            "What if {entity} were different?",
            "How would it change if {fact} were not true?",
        ],
        "application": [
            "How would you apply {fact} to {scenario}?",
            "Give an example of {entity}.",
        ],
        "edge_case": [
            "What are the limitations of {fact}?",
            "When does {fact} not apply?",
        ],
    }

    def __init__(self, atomic_items: List[AtomicItem]):
        self.items = atomic_items
        self.probe_connections = defaultdict(list)  # item_idx -> [(probe_type, template_idx)]
        self._build_graph()

    def _build_graph(self):
        """Build connections between items and applicable probes."""
        for i, item in enumerate(self.items):
            for probe_type, templates in self.PROBE_TYPES.items():
                # Simple heuristic: connect all templates to all items
                # In practice, you'd filter based on item_type and content
                for j, template in enumerate(templates):
                    self.probe_connections[i].append((probe_type, j))

    def get_instantiations(self, item_idx: int, probe_type: str) -> List[str]:
        """Get question templates for a specific item and probe type."""
        templates = []
        for p_type, t_idx in self.probe_connections[item_idx]:
            if p_type == probe_type:
                templates.append(self.PROBE_TYPES[p_type][t_idx])
        return templates


def parse_conversation_to_atomic_items(conversation: List[Dict[str, str]]) -> List[AtomicItem]:
    """
    Parse a conversation into atomic facts, claims, definitions, etc.
    This is a simplified version - in practice, use an LLM or NLP tools.
    """
    items = []

    for msg_idx, message in enumerate(conversation):
        role = message.get("role", "")
        content = message.get("content", "")

        # Skip system messages for now
        if role == "system":
            continue

        # Simple heuristic: split on sentence boundaries
        sentences = re.split(r'[.!?]+', content)

        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 10:  # skip very short fragments
                continue

            # Extract entities (simple: capitalized words)
            entities = re.findall(r'\b[A-Z][a-z]+\b', sent)

            # Classify item type (simple heuristics)
            item_type = "fact"
            if any(word in sent.lower() for word in ["is defined as", "means", "refers to"]):
                item_type = "definition"
            elif any(word in sent.lower() for word in ["should", "must", "need to"]):
                item_type = "procedure"
            elif any(word in sent.lower() for word in ["think", "believe", "probably"]):
                item_type = "claim"

            items.append(AtomicItem(
                text=sent,
                item_type=item_type,
                source_message_idx=msg_idx,
                entities=entities
            ))

    return items


def generate_questions(
    conversation: List[Dict[str, str]],
    k_per_item: int = 3,
    enforce_coverage: bool = True
) -> List[str]:
    """
    Generate questions from a conversation using self-questioning.

    Args:
        conversation: List of message dicts with 'role' and 'content'
        k_per_item: Minimum number of questions per atomic item
        enforce_coverage: Ensure each item appears in at least k questions

    Returns:
        List of generated questions
    """
    # Step 1: Parse into atomic items
    items = parse_conversation_to_atomic_items(conversation)

    if not items:
        return []

    # Step 2: Build content graph
    graph = ContentGraph(items)

    # Step 3: Generate questions with coverage constraints
    questions = []
    item_coverage = defaultdict(int)

    for item_idx, item in enumerate(items):
        # Ensure this item appears in at least k_per_item questions
        for probe_type in graph.PROBE_TYPES.keys():
            if not enforce_coverage and item_coverage[item_idx] >= k_per_item:
                break

            templates = graph.get_instantiations(item_idx, probe_type)
            for template in templates[:1]:  # Take first template per probe type
                # Instantiate template with item content
                question = instantiate_question_template(template, item)
                if question:
                    questions.append(question)
                    item_coverage[item_idx] += 1

                    if item_coverage[item_idx] >= k_per_item:
                        break

    # Deduplicate
    questions = list(dict.fromkeys(questions))

    return questions


def instantiate_question_template(template: str, item: AtomicItem) -> Optional[str]:
    """
    Fill in a question template with content from an atomic item.
    This is simplified - in practice, use an LLM to generate fluent questions.
    """
    # Very simple template filling - just return generic questions
    if "{entity}" in template and item.entities:
        entity = item.entities[0]
        question = template.replace("{entity}", entity)
        question = question.replace("{verb}", "is")
        return question
    elif "{fact}" in template:
        # For fact-based templates, ask about the item directly
        return f"What does the conversation say about: {item.text[:50]}...?"
    else:
        # Generic question about the item
        return f"According to the conversation, {item.text.lower()}?"


def filter_questions(
    questions: List[str],
    conversation: List[Dict[str, str]],
    min_quality_score: float = 0.5
) -> List[str]:
    """
    Filter questions by quality (fluency, specificity, answerability).
    This is a placeholder - in practice, use a discriminator model.
    """
    filtered = []

    for q in questions:
        # Simple heuristics for quality
        score = 1.0

        # Penalize very short questions
        if len(q) < 10:
            score *= 0.3

        # Penalize questions without question marks
        if not q.strip().endswith('?'):
            score *= 0.5

        # Penalize template artifacts
        if '{' in q or '}' in q:
            score *= 0.1

        if score >= min_quality_score:
            filtered.append(q)

    return filtered


# -----------------------------------------------------------------------------
# Teacher Annotation (Section 3 of the formal method)
# -----------------------------------------------------------------------------

@dataclass
class TeacherSignal:
    """Teacher's output for a single question."""
    question: str
    answer_text: str  # Final answer without CoT
    token_logits: torch.Tensor  # [T, V] - logits at each position
    token_ids: torch.Tensor  # [T] - decoded token sequence
    mean_entropy: float  # Mean token entropy (for confidence)
    weight: float  # Example weight for training


def collect_teacher_signals(
    questions: List[str],
    conversation: List[Dict[str, str]],
    teacher_model,
    tokenizer,
    device: str = "cuda",
    temperature: float = 1.0,
    max_new_tokens: int = 256
) -> List[TeacherSignal]:
    """
    Collect teacher model outputs with conversation context.

    Args:
        questions: List of questions to ask
        conversation: The context conversation
        teacher_model: Model with access to conversation
        tokenizer: Tokenizer
        device: Device to run on
        temperature: Softmax temperature for soft targets
        max_new_tokens: Max tokens to generate

    Returns:
        List of TeacherSignal objects
    """
    from nanochat.engine import Engine

    engine = Engine(teacher_model, tokenizer)
    signals = []

    for question in questions:
        # Build context: conversation + question
        messages = conversation + [{"role": "user", "content": question}]

        # Render conversation and get teacher response
        # We need to extract logits during generation
        teacher_model.eval()
        with torch.no_grad():
            # This is simplified - in practice, modify Engine to return logits
            # For now, we'll do a forward pass to get logits
            ids, _ = tokenizer.render_conversation(messages)
            prompt_ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)

            # Get teacher's generation
            response = engine.generate(messages, max_new_tokens=max_new_tokens, temperature=temperature)

            # Extract answer text
            answer_text = response.strip()

            # For logits, we need to do another forward pass
            # Tokenize the full sequence (prompt + answer)
            full_messages = messages + [{"role": "assistant", "content": answer_text}]
            full_ids, _ = tokenizer.render_conversation(full_messages)

            # Get logits for the answer portion
            full_tensor = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
            with torch.amp.autocast(device_type=device if device == "cuda" else "cpu", dtype=torch.bfloat16):
                logits = teacher_model(full_tensor[:, :-1])  # [1, T, V]

            # Extract logits corresponding to answer tokens
            prompt_len = len(ids) - 1  # -1 because model inputs are shifted
            answer_logits = logits[0, prompt_len:]  # [T_answer, V]
            answer_token_ids = full_tensor[0, len(ids):]  # Answer tokens

            # Compute entropy for confidence
            probs = F.softmax(answer_logits / temperature, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            mean_entropy = entropy.mean().item()

            # Compute weight (simplified version of equation in §4.3)
            # Lower entropy = higher confidence = higher weight
            weight = torch.exp(-0.1 * mean_entropy).item()

            signals.append(TeacherSignal(
                question=question,
                answer_text=answer_text,
                token_logits=answer_logits.cpu(),
                token_ids=answer_token_ids.cpu(),
                mean_entropy=mean_entropy,
                weight=weight
            ))

    return signals


# -----------------------------------------------------------------------------
# Distillation Loss Functions (Section 4 of the formal method)
# -----------------------------------------------------------------------------

def kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    KL divergence between teacher and student distributions (§4.1).

    Args:
        student_logits: [T, V] - student's logits
        teacher_logits: [T, V] - teacher's logits
        temperature: Temperature for softening distributions

    Returns:
        Scalar loss
    """
    # Soften distributions with temperature
    p_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)

    # KL(p_T || p_S) = sum_v p_T(v) * log(p_T(v) / p_S(v))
    kl = F.kl_div(log_p_student, p_teacher, reduction='batchmean')

    # Scale by temperature^2 (standard practice in distillation)
    return kl * (temperature ** 2)


def hard_ce_loss(
    student_logits: torch.Tensor,
    target_tokens: torch.Tensor
) -> torch.Tensor:
    """
    Hard cross-entropy loss on teacher's decoded tokens (§4.2).

    Args:
        student_logits: [T, V] - student's logits
        target_tokens: [T] - teacher's token sequence

    Returns:
        Scalar loss
    """
    return F.cross_entropy(student_logits, target_tokens, reduction='mean')


def answer_similarity_loss(
    student_text: str,
    teacher_text: str,
    tokenizer
) -> float:
    """
    Similarity loss on final answer text (§4.2).
    Simplified version using token-level F1.

    Args:
        student_text: Student's generated answer
        teacher_text: Teacher's answer
        tokenizer: Tokenizer

    Returns:
        Dissimilarity score (1 - similarity)
    """
    # Tokenize both
    s_tokens = set(tokenizer.encode(student_text))
    t_tokens = set(tokenizer.encode(teacher_text))

    # Compute F1 score
    if not s_tokens or not t_tokens:
        return 1.0

    overlap = len(s_tokens & t_tokens)
    precision = overlap / len(s_tokens) if s_tokens else 0
    recall = overlap / len(t_tokens) if t_tokens else 0

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return 1.0 - f1


def compute_total_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    teacher_tokens: torch.Tensor,
    weight: float,
    temperature: float = 1.0,
    lambda_ce: float = 0.5,
    lambda_kl: float = 1.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Total distillation loss (§4.4).

    Args:
        student_logits: [T, V] - student's logits
        teacher_logits: [T, V] - teacher's logits
        teacher_tokens: [T] - teacher's decoded tokens
        weight: Per-example weight
        temperature: Temperature for soft targets
        lambda_ce: Weight for hard CE loss
        lambda_kl: Weight for KL loss

    Returns:
        Total loss and dict of individual loss components
    """
    # KL divergence on soft targets
    loss_kl = kl_divergence_loss(student_logits, teacher_logits, temperature)

    # Hard CE on teacher's tokens
    loss_ce = hard_ce_loss(student_logits, teacher_tokens)

    # Weighted combination
    total_loss = weight * (lambda_kl * loss_kl + lambda_ce * loss_ce)

    loss_dict = {
        "kl": loss_kl.item(),
        "ce": loss_ce.item(),
        "total": total_loss.item(),
        "weight": weight,
    }

    return total_loss, loss_dict


# -----------------------------------------------------------------------------
# Curriculum and Training Phases (Section 5)
# -----------------------------------------------------------------------------

def categorize_questions_by_difficulty(
    questions: List[str],
    items: List[AtomicItem]
) -> Dict[str, List[str]]:
    """
    Categorize questions into curriculum phases (§5).

    Returns:
        Dict mapping phase name to question list
    """
    phases = {
        "recall": [],      # Phase A: extractive, short
        "application": [], # Phase B: how/why
        "robustness": [],  # Phase C: counterfactual
    }

    for q in questions:
        q_lower = q.lower()

        # Phase C: Counterfactual/Robustness
        if any(word in q_lower for word in ["what if", "would", "could", "different"]):
            phases["robustness"].append(q)
        # Phase B: Application
        elif any(word in q_lower for word in ["how", "why", "explain", "example"]):
            phases["application"].append(q)
        # Phase A: Recall (default)
        else:
            phases["recall"].append(q)

    return phases


# -----------------------------------------------------------------------------
# Evaluation Protocol (Section 6)
# -----------------------------------------------------------------------------

def evaluate_distilled_model(
    student_model,
    teacher_model,
    tokenizer,
    eval_questions: List[str],
    conversation: List[Dict[str, str]],
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Evaluate distilled student model against teacher.

    Returns:
        Dict of evaluation metrics
    """
    from nanochat.engine import Engine

    student_engine = Engine(student_model, tokenizer)
    teacher_engine = Engine(teacher_model, tokenizer)

    metrics = {
        "exact_match": 0.0,
        "f1": 0.0,
        "kl_divergence": 0.0,
    }

    for question in eval_questions:
        # Get student answer (without context)
        student_messages = [{"role": "user", "content": question}]
        student_answer = student_engine.generate(student_messages, max_new_tokens=128)

        # Get teacher answer (with context)
        teacher_messages = conversation + [{"role": "user", "content": question}]
        teacher_answer = teacher_engine.generate(teacher_messages, max_new_tokens=128)

        # Compute metrics
        if student_answer.strip() == teacher_answer.strip():
            metrics["exact_match"] += 1.0

        # F1 score
        s_tokens = set(tokenizer.encode(student_answer))
        t_tokens = set(tokenizer.encode(teacher_answer))
        overlap = len(s_tokens & t_tokens)

        if s_tokens and t_tokens:
            precision = overlap / len(s_tokens)
            recall = overlap / len(t_tokens)
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
                metrics["f1"] += f1

    # Average over questions
    n = len(eval_questions) if eval_questions else 1
    metrics = {k: v / n for k, v in metrics.items()}

    return metrics
