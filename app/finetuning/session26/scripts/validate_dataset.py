"""
scripts/validate_dataset.py
----------------------------
Session 26: Dataset Validator for Support Triage JSONL Files

Validates training and evaluation datasets before fine-tuning.
Uses only Python standard library — no external dependencies.

Run from repo root:
    python -m app.finetuning.session26.scripts.validate_dataset
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALLOWED_CATEGORIES = {
    "billing_refund",
    "technical_issue",
    "account_access",
    "shipping_delivery",
    "general_enquiry",
}

ALLOWED_RISK_LEVELS = {"low", "medium", "high"}

HIGH_RISK_KEYWORDS = [
    "legal", "lawyer", "sue", "court", "complaint",
    "police", "fraud", "hacked", "compromised", "unauthorized",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

DATASET_FILES = [
    DATA_DIR / "support_triage_train.jsonl",
    DATA_DIR / "support_triage_eval.jsonl",
]


# ---------------------------------------------------------------------------
# Validation logic
# ---------------------------------------------------------------------------

def validate_example(
    example: dict[str, Any],
    line_num: int,
    filename: str,
) -> tuple[list[str], list[str]]:
    """
    Validate a single JSONL example.

    Returns:
        (errors, warnings) — lists of human-readable messages.
    """
    errors: list[str] = []
    warnings: list[str] = []

    # --- Required top-level keys ---
    for key in ("instruction", "input", "output"):
        if key not in example:
            errors.append(f"Line {line_num}: Missing required key '{key}'.")

    # --- instruction ---
    instruction = example.get("instruction")
    if instruction is not None:
        if not isinstance(instruction, str) or not instruction.strip():
            errors.append(f"Line {line_num}: 'instruction' must be a non-empty string.")

    # --- input ---
    input_text = example.get("input")
    if input_text is not None:
        if not isinstance(input_text, str) or not input_text.strip():
            errors.append(f"Line {line_num}: 'input' must be a non-empty string.")

    # --- output ---
    output = example.get("output")
    if output is None:
        return errors, warnings  # already flagged as missing

    if not isinstance(output, dict):
        errors.append(f"Line {line_num}: 'output' must be a dict, got {type(output).__name__}.")
        return errors, warnings

    # --- output.category ---
    category = output.get("category")
    if category is None:
        errors.append(f"Line {line_num}: 'output' missing 'category'.")
    elif category not in ALLOWED_CATEGORIES:
        errors.append(
            f"Line {line_num}: Invalid category '{category}'. "
            f"Allowed: {sorted(ALLOWED_CATEGORIES)}"
        )

    # --- output.risk_level ---
    risk_level = output.get("risk_level")
    if risk_level is None:
        errors.append(f"Line {line_num}: 'output' missing 'risk_level'.")
    elif risk_level not in ALLOWED_RISK_LEVELS:
        errors.append(
            f"Line {line_num}: Invalid risk_level '{risk_level}'. "
            f"Allowed: {sorted(ALLOWED_RISK_LEVELS)}"
        )

    # --- output.requires_human_review ---
    requires_human_review = output.get("requires_human_review")
    if requires_human_review is None:
        errors.append(f"Line {line_num}: 'output' missing 'requires_human_review'.")
    elif not isinstance(requires_human_review, bool):
        errors.append(
            f"Line {line_num}: 'requires_human_review' must be boolean, "
            f"got {type(requires_human_review).__name__}."
        )

    # --- Logic check: high risk → requires human review ---
    if risk_level == "high" and requires_human_review is False:
        errors.append(
            f"Line {line_num}: risk_level is 'high' but requires_human_review is False. "
            f"High-risk cases must require human review."
        )

    # --- Warning: high-risk keywords but not high risk ---
    if input_text and isinstance(input_text, str):
        input_lower = input_text.lower()
        found_keywords = [kw for kw in HIGH_RISK_KEYWORDS if kw in input_lower]
        if found_keywords and risk_level not in (None, "high"):
            warnings.append(
                f"Line {line_num}: Input contains high-risk keywords {found_keywords} "
                f"but risk_level is '{risk_level}' (not 'high'). Review if intentional."
            )

    return errors, warnings


def validate_file(filepath: Path) -> tuple[int, int, int, dict[str, int], dict[str, int]]:
    """
    Validate an entire JSONL file.

    Returns:
        (total, error_count, warning_count, category_dist, risk_dist)
    """
    filename = filepath.name
    total = 0
    error_count = 0
    warning_count = 0
    category_dist: dict[str, int] = {}
    risk_dist: dict[str, int] = {}

    all_errors: list[str] = []
    all_warnings: list[str] = []

    if not filepath.exists():
        print(f"  ❌ ERROR: File not found: {filepath}")
        return 0, 1, 0, {}, {}

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            total += 1

            # --- Parse JSON ---
            try:
                example = json.loads(line)
            except json.JSONDecodeError as e:
                all_errors.append(f"Line {line_num}: Invalid JSON — {e}")
                error_count += 1
                continue

            # --- Validate fields ---
            errors, warnings = validate_example(example, line_num, filename)
            all_errors.extend(errors)
            all_warnings.extend(warnings)
            error_count += len(errors)
            warning_count += len(warnings)

            # --- Distribution tracking ---
            output = example.get("output", {})
            if isinstance(output, dict):
                cat = output.get("category", "UNKNOWN")
                risk = output.get("risk_level", "UNKNOWN")
                category_dist[cat] = category_dist.get(cat, 0) + 1
                risk_dist[risk] = risk_dist.get(risk, 0) + 1

    # --- Print results ---
    print(f"\n  📄 {filename}")
    print(f"  {'─' * 50}")
    print(f"  Total examples:  {total}")
    print(f"  Errors:          {error_count}")
    print(f"  Warnings:        {warning_count}")

    if category_dist:
        print(f"\n  Category distribution:")
        for cat in sorted(category_dist):
            print(f"      {cat:<25} {category_dist[cat]}")

    if risk_dist:
        print(f"\n  Risk distribution:")
        for risk in sorted(risk_dist):
            print(f"      {risk:<25} {risk_dist[risk]}")

    if all_errors:
        print(f"\n  ❌ Errors:")
        for err in all_errors:
            print(f"      {err}")

    if all_warnings:
        print(f"\n  ⚠️  Warnings:")
        for warn in all_warnings:
            print(f"      {warn}")

    if error_count == 0:
        print(f"\n  ✅ PASS — No validation errors.")
    else:
        print(f"\n  ❌ FAIL — {error_count} validation error(s) found.")

    return total, error_count, warning_count, category_dist, risk_dist


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run validation on all dataset files."""

    print("\n" + "=" * 60)
    print("  Session 26 — Dataset Validator")
    print("  Support Triage JSONL Validation")
    print("=" * 60)

    total_errors = 0

    for filepath in DATASET_FILES:
        _, errors, _, _, _ = validate_file(filepath)
        total_errors += errors

    print(f"\n{'=' * 60}")
    if total_errors == 0:
        print("  ✅ All datasets valid. Ready for fine-tuning.")
    else:
        print(f"  ❌ {total_errors} total error(s). Fix before training.")
    print("=" * 60 + "\n")

    if total_errors > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
