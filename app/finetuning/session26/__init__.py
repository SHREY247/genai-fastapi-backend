"""
Session 26: Fine-Tuning Open-Source Models with PEFT, LoRA/QLoRA & Unsloth

This session demonstrates instruction-style supervised fine-tuning (SFT)
for structured support triage.

Core teaching points:
    - Fine-tuning adapts model BEHAVIOR, not knowledge.
    - SFT is the supervised training method.
    - Instruction fine-tuning is the dataset format.
    - PEFT makes training efficient (no full model retraining).
    - LoRA / QLoRA are adapter techniques within PEFT.
    - Unsloth is the framework used to run training efficiently.
    - Evaluation is still required after fine-tuning.

Task:
    Input:  Customer support message (free text)
    Output: Structured JSON with category, risk_level, requires_human_review
"""
