# Session 26 — Fine-Tuning Open-Source Models with PEFT, LoRA/QLoRA & Unsloth

> **Session 25 taught you WHEN to fine-tune. Session 26 shows you HOW.**

---

## What This Session Teaches

This session demonstrates **instruction-style supervised fine-tuning (SFT)** for structured support triage using open-source models.

Students learn:
- Fine-tuning adapts model **behavior**, not knowledge
- SFT is the supervised training method
- Instruction fine-tuning is the dataset format
- PEFT makes training efficient (no full model retraining)
- LoRA / QLoRA are adapter techniques within PEFT
- Unsloth is the framework used to run training efficiently
- Evaluation is still required after fine-tuning

---

## Concept Hierarchy

```
Fine-tuning
└── Supervised Fine-Tuning (SFT)
    └── Instruction fine-tuning format
        └── PEFT (Parameter-Efficient Fine-Tuning)
            └── LoRA / QLoRA (adapter techniques)
                └── Unsloth (implementation framework)
                    └── Open-source instruct model (Qwen2.5-0.5B-Instruct)
```

---

## Task

**Input:**
Customer support message (free text)

**Output:**
```json
{
  "category": "billing_refund",
  "risk_level": "high",
  "requires_human_review": true
}
```

---

## Allowed Labels

### Categories
| Category | Description |
|---|---|
| `billing_refund` | Payment issues, charges, refunds, invoices |
| `technical_issue` | App bugs, crashes, errors, API problems |
| `account_access` | Login issues, password resets, account security |
| `shipping_delivery` | Package tracking, delivery issues, wrong items |
| `general_enquiry` | Business hours, pricing, documentation, feedback |

### Risk Levels
| Risk Level | When to Use |
|---|---|
| `low` | Simple status queries, general questions |
| `medium` | Standard complaints, delays, minor issues |
| `high` | Legal threats, fraud, hacked accounts, stolen packages |

### Rules
- `requires_human_review` must be boolean
- If `risk_level` is `"high"`, `requires_human_review` must be `true`
- Legal threats → high risk
- Account compromise / hacked → high risk
- Fraud / unauthorized charges → high risk

---

## Files

```
app/finetuning/session26/
├── __init__.py                                          # Package docstring
├── data/
│   ├── support_triage_train.jsonl                       # 50 training examples
│   └── support_triage_eval.jsonl                        # 15 held-out eval examples
├── scripts/
│   ├── __init__.py                                      # Scripts package
│   ├── validate_dataset.py                              # JSONL schema + logic validator
│   └── evaluate_outputs.py                              # Post-training output evaluator
├── notebooks/
│   └── session26_lora_unsloth_support_triage.ipynb      # Colab training notebook
├── requirements-colab.txt                               # GPU training dependencies
└── README.md                                            # This file
```

---

## Local Validation (No GPU Required)

### Validate datasets

```bash
python -m app.finetuning.session26.scripts.validate_dataset
```

Checks:
- Valid JSON on every line
- Required keys present (`instruction`, `input`, `output`)
- Allowed categories and risk levels
- Boolean `requires_human_review`
- High risk → requires human review
- Warns on high-risk keywords with non-high risk level
- Prints category and risk distribution

### Evaluate outputs

```bash
python -m app.finetuning.session26.scripts.evaluate_outputs
```

Runs with built-in demo predictions (no model needed):
- Parses predicted output (dict or JSON string)
- Checks schema validity
- Checks label accuracy vs expected
- Checks business logic rules
- Prints per-case results and summary

---

## Colab Workflow

1. **Open notebook** in Google Colab (GPU runtime)
2. **Install dependencies** from `requirements-colab.txt`
3. **Upload or mount** dataset files
4. **Validate** examples (schema + labels)
5. **Load** open-source model with Unsloth (`unsloth/Qwen2.5-0.5B-Instruct`)
6. **Apply** LoRA/QLoRA adapter configuration
7. **Train** adapter with SFTTrainer (small epochs for demo)
8. **Compare** before/after inference outputs
9. **Evaluate** structured outputs for correctness
10. **Save** adapter with `save_pretrained()`

---

## Teaching Notes

### We do not fine-tune facts. We fine-tune behavior.
Fine-tuning does not teach the model new information. It teaches the model to produce outputs in a consistent structure, tone, or format. For new knowledge, use RAG (Session 7).

### RAG is for changing/private/latest knowledge.
If the support policies change frequently, those belong in a retrieval system, not baked into model weights.

### Fine-tuning is for repeated behavior patterns.
When you need the model to consistently output structured JSON, maintain a specific classification schema, or follow a standard response format — that's a fine-tuning use case.

### PEFT makes fine-tuning practical.
Full model fine-tuning requires updating billions of parameters. PEFT techniques like LoRA only train a small number of adapter parameters (often < 1% of the model), making training fast and resource-efficient.

### LoRA/QLoRA are adapter techniques.
- **LoRA** (Low-Rank Adaptation): adds small trainable matrices to frozen model layers
- **QLoRA**: combines LoRA with 4-bit quantization for even lower memory usage

### Unsloth is the implementation framework.
Unsloth optimizes the training pipeline for speed and memory efficiency on consumer GPUs and Colab.

### Validation and evaluation are still mandatory.
A fine-tuned model can still produce invalid JSON, wrong categories, or incorrect risk assessments. Post-training evaluation (Session 24 concepts) is not optional.

### A fine-tuned model can still make mistakes.
Fine-tuning improves consistency but does not guarantee correctness. High-risk outputs still need HITL (Session 25 framework).

### High-risk outputs still need HITL.
Even after fine-tuning, outputs classified as high-risk must go through human review. Fine-tuning reduces errors; it does not eliminate them.

---

## Connection to Session 25

Session 25 identified when fine-tuning is the right architecture choice:

| Session 25 Flag | Session 26 Implementation |
|---|---|
| `needs_consistent_format = True` | Structured JSON output training |
| `needs_behavior_adaptation = True` | Domain-specific classification behavior |
| `needs_consistent_style = True` | Consistent triage output format |

Session 25 also identified what fine-tuning is NOT:
- Not a replacement for RAG (knowledge)
- Not a replacement for HITL (safety)
- Not a replacement for deterministic code (business rules)

---

## What Is Intentionally NOT Covered

| Topic | Why Not Here |
|---|---|
| Full model fine-tuning | Too expensive for classroom; PEFT is the practical approach |
| RLHF / DPO | Advanced alignment techniques — separate session |
| Model deployment | Infrastructure concern, not training |
| Prompt engineering | Covered in earlier sessions |
| RAG integration | Separate architecture layer (Sessions 7–12) |
| Multi-GPU training | Production scale, not classroom scope |

---

## Session Progression

| Session | Focus |
|---|---|
| Sessions 7–12 | RAG foundations and retrieval engineering |
| Sessions 13–20 | Agent intelligence and planning |
| Sessions 21–24 | Stateful workflows → production reliability |
| Session 25 | Architecture decision framework |
| **Session 26** | **Fine-tuning: from dataset to adapter to evaluation** |

**Session 26 implements one of the architecture layers identified in Session 25: behavior adaptation through supervised fine-tuning.**
