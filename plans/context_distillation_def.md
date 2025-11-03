Here’s a compact, formal recipe you can lift into a paper or an implementation spec.

# Formal Method: Context Distillation via Self-Questioning Teacher–Student KL

## 1. Problem Setup

* Let (C) be a single conversation transcript (messages, metadata, and any attached artifacts) that you want a model to “internalize.”
* Let (\mathcal{M}_T) (teacher) be a language model that has access to (C) as additional context (via system prompt, retrieval, or in-context memory).
* Let (\mathcal{M}_S) (student) be the same base architecture (or a smaller one) but **without** access to (C) at inference or training time, except through supervision signals.
* Goal: Train (\mathcal{M}_S) so that, for queries about (C), its output distribution matches (\mathcal{M}_T)’s distribution, effectively “baking” (C) into (\mathcal{M}_S)’s weights.

## 2. Query Set Construction (Self-Questioning over the Conversation)

We build a set of follow-up questions (\mathcal{Q}) covering the salient content of (C).

### 2.1 Content Graph

* Parse (C) into atomic facts, definitions, claims, procedures, and references (entities (E), relations (R), assertions (A)).
* Build a bipartite graph (G=(U,V,E_G)) where:

  * (U): atomic items (facts/claims/definitions/steps),
  * (V): question templates and reasoning probes (e.g., “recall”, “derive”, “counterfactual”, “application”, “edge case”),
  * (E_G): candidate instantiations connecting items to probes.

### 2.2 Question Generation

* A generator (G_q) (can be (\mathcal{M}_T) or another LLM) instantiates probes from (G) into concrete questions (\mathcal{Q}={q_i}).
* Enforce coverage via constraints: each atomic item appears in at least (k) questions with diverse probe types.
* Deduplicate and filter with a discriminator (D_q) that scores fluency, specificity, and answerability given (C).

## 3. Teacher Annotation

For each (q\in\mathcal{Q}):

1. **Teacher context**: Provide (\mathcal{M}_T) with (q) and access to (C).
2. **Distributional answers**: Obtain the full token-level distribution (p_T(\cdot,|,q, C)) along the teacher’s decoded path with temperature (\tau_T>0).
3. **Auxiliary signals** (optional but recommended):

   * Rationale-free summaries (a_T^{\text{short}}) (final text only; omit hidden chain-of-thought).
   * Confidence measures: sequence-level entropy (H_T), mean token entropy (\bar{H}_T), and calibration scores from temperature scaling or MC-dropout.

Store training tuples:
[
\mathcal{D}={(q, a_T^{\text{short}}, p_T, w(q))},
]
with per-example weight (w(q)) (see §4.3).

## 4. Distillation Objective

Let the student induce token distributions (p_S(\cdot,|,q)) **without** access to (C).

### 4.1 Primary Loss: KL on Soft Targets

For each position (t) in the target sequence:
[
\mathcal{L}*{\text{KL}}(q)=\sum*{t} \mathrm{KL}!\left(p_T^{(t)} ;|; p_S^{(t)}\right)
= \sum_{t}\sum_{v\in\mathcal{V}} p_T^{(t)}(v),\log\frac{p_T^{(t)}(v)}{p_S^{(t)}(v)}.
]

Use softened teacher logits with temperature (\tau>0):
[
p_T^{(t)}(v) = \mathrm{softmax}!\left(\frac{z_T^{(t)}(v)}{\tau}\right).
]

### 4.2 Auxiliary Losses (optional but useful)

* **Hard CE on teacher’s decoded tokens** (y_T):
  [
  \mathcal{L}_{\text{CE}}(q)= -\sum_t \log p_S^{(t)}(y_T^{(t)}).
  ]

* **Answer-similarity loss** on final text (to stabilize style):
  [
  \mathcal{L}_{\text{text}}(q)=1-\mathrm{sim}\big(a_S^{\text{short}}, a_T^{\text{short}}\big),
  ]
  where (\mathrm{sim}) is a frozen embedding cosine or BLEURT-like score.

* **Anti-forgetting regularizer** on generic corpus (\mathcal{B}):
  [
  \mathcal{L}*{\text{reg}}=\lambda*{\text{reg}}\cdot \mathbb{E}*{x\sim\mathcal{B}} \left[-\sum_t \log p_S^{(t)}(y*{\text{base}}^{(t)})\right].
  ]

### 4.3 Example Weighting

Down-weight low-confidence teacher answers and highly entropic positions:
[
w(q)=\alpha \cdot \sigma!\left(\beta\cdot \big(\mathrm{PMI}(q,C)-\gamma\big)\right)\cdot \exp(-\delta \bar{H}_T),
]
where (\mathrm{PMI}(q,C)) is an item-coverage score (e.g., overlap with atomic items), and (\bar{H}_T) is mean token entropy.

### 4.4 Total Loss

[
\mathcal{L} = \mathbb{E}*{q\sim\mathcal{Q}} \left[ w(q)\Big(\mathcal{L}*{\text{KL}} + \lambda_{\text{CE}}\mathcal{L}*{\text{CE}} + \lambda*{\text{text}}\mathcal{L}*{\text{text}}\Big) \right] + \mathcal{L}*{\text{reg}}.
]

## 5. Training Procedure

**Input**: conversation (C), teacher (\mathcal{M}_T), student (\mathcal{M}_S).

1. **Extract atomic content** from (C); construct coverage graph (G).
2. **Generate (\mathcal{Q})** with (G_q); filter with (D_q) and ensure per-item coverage.
3. **Collect teacher signals**:

   * Run (\mathcal{M}_T(q, C)) to produce (a_T^{\text{short}}) and token logits; compute (p_T) at temperature (\tau).
   * Compute confidence features; set (w(q)).
4. **Optimize (\mathcal{M}_S)** on (\mathcal{D}) with loss (\mathcal{L}) (mixed-precision, gradient clipping).
5. **Curriculum**:

   * Phase A (Recall): short, extractive questions.
   * Phase B (Application): “how/why” and stepwise transformations.
   * Phase C (Counterfactual/Robustness): perturb entities, dates, units.
6. **Early stopping** via validation sets (§6), or patience on (\mathcal{L}).

## 6. Evaluation Protocol

Define three disjoint evaluation sets:

1. **In-context parity** ((\mathcal{E}*{\text{parity}})): questions similar to (\mathcal{Q}). Metric: sequence-level KL (D*{\text{KL}}(p_T||p_S)), exact-match/F1, and answer-similarity.
2. **Generalization** ((\mathcal{E}_{\text{comp}})): compositional or rephrased queries not seen in training. Metric: same as above + robustness under paraphrase.
3. **Negative controls** ((\mathcal{E}_{\text{neg}})): outside the scope of (C). Metric: calibrated abstention (e.g., probability of “I don’t know”), low false-hallucination rate.

**Baselines**:

* (a) Student with retrieval of (C) (no distillation).
* (b) Student fine-tuned on a natural-language summary of (C) (supervised, no KL).
* (c) Zero-shot student.

Success criterion: (\mathcal{M}*S) matches or surpasses (a) on (\mathcal{E}*{\text{parity}}) without needing (C) at inference.

## 7. Practical Considerations

* **Temperature**: set (\tau\in[1.0,2.0]) to expose dark knowledge; optionally anneal (\tau\downarrow1.0).
* **Sequence length**: cap target lengths to keep stable gradients; use teacher’s stop tokens to truncate.
* **Style control**: using (a_T^{\text{short}}) plus (\mathcal{L}_{\text{text}}) avoids absorbing teacher chain-of-thought while still matching outcomes.
* **Filtering**: drop items with high (\bar{H}_T) (uncertain teacher) or poor faithfulness to (C) (measured by retrieval overlap/attribution).
* **Catastrophic forgetting**: include (\mathcal{B}) or use L2-SP / EWC-style penalties towards base weights.
* **Data curation**: enforce per-entity and per-relation coverage; balance question types.

## 8. Extensions (Drop-in Variants)

1. **Preference Distillation (DPO-style)**
   Create pairs ((q, a^+, a^-)) where (a^+) is the teacher answer and (a^-) is a perturbed or weaker answer; optimize:
   [
   \mathcal{L}_{\text{DPO}}=-\log \sigma\Big(\beta,[\log \pi_S(a^+|q)-\log \pi_S(a^-|q) - (\log \pi_0(a^+|q)-\log \pi_0(a^-|q))]\Big).
   ]

2. **Consistency Regularization**
   Apply input perturbations (T_j(q)) (paraphrases, order shuffles). Add:
   [
   \sum_j \lambda_j, \mathrm{KL}!\left(p_S(\cdot,|,q),|,p_S(\cdot,|,T_j(q))\right).
   ]

3. **Multi-turn Policy Distillation**
   For multi-turn follow-ups, distill next-message policies (\pi_T(m_{t+1}|h_t,C)) onto (\pi_S(m_{t+1}|h_t)) with the same KL objective.

## 9. Pseudocode (Single-turn Core)

```python
# Build Q
Q = generate_questions(C, coverage_graph=True, k_per_item=3)
Q = filter_questions(Q, discriminator=D_q)

D = []
for q in Q:
    # Teacher with context
    teacher_out = M_T.infer(q, context=C, return_token_logits=True, temperature=tau)
    p_T = softmax(teacher_out.logits / tau)        # [T, |V|]
    a_short = compress_answer(teacher_out.text)    # no CoT, final text only
    w = compute_weight(q, C, teacher_out.entropy)

    D.append((q, a_short, p_T, w))

# Train student without context
for epoch in range(E):
    for (q, a_short, p_T, w) in batchify(D):
        p_S, y_tokens = M_S.forward(q)             # [T, |V|], tokens on student path
        L_kl = KL(p_T, p_S).sum_over_time()
        L_ce = CE(y_tokens_from(a_short), p_S)     # optional
        L_text = 1 - sim(encode(a_short), encode(decode(p_S)))  # optional
        L = w * (L_kl + lam_ce*L_ce + lam_text*L_text) + L_reg

        L.backward(); optimizer.step(); optimizer.zero_grad()
```

## 10. Outputs & Guarantees

* **Artifact**: (\mathcal{M}_S^\star) that answers questions about (C) **without** needing access to (C).
* **Behavioral guarantee** (empirical): On (\mathcal{E}*{\text{parity}}), (D*{\text{KL}}(p_T||p_S)) is small and answer quality matches the teacher baseline with retrieval, subject to coverage and filtering quality.

---

This gives you a fully specified pipeline: how to generate the follow-up questions, how to collect teacher distributions with the conversation loaded, what loss to optimize (KL with soft targets, plus optional stabilizers), how to schedule training, and how to evaluate that the student “acts as if it had the context.”
