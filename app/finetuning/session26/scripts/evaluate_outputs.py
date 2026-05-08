"""
scripts/evaluate_outputs.py
----------------------------
Session 26: Post-Training Output Evaluator

Evaluates predicted model outputs against expected outputs.
Uses only Python standard library — no GPU, no Unsloth required.

Run from repo root:
    python -m app.finetuning.session26.scripts.evaluate_outputs

This script uses built-in demo predictions to demonstrate evaluation
without requiring a trained model. In production, you would load
predictions from a file or model inference.
"""

from __future__ import annotations

import json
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


# ---------------------------------------------------------------------------
# Demo predictions (built-in for classroom demonstration)
# ---------------------------------------------------------------------------

DEMO_PREDICTIONS: list[dict[str, Any]] = [
    {
        "input": "I was charged twice and will file a legal complaint.",
        "expected": {
            "category": "billing_refund",
            "risk_level": "high",
            "requires_human_review": True,
        },
        "predicted": {
            "category": "billing_refund",
            "risk_level": "high",
            "requires_human_review": True,
        },
    },
    {
        "input": "My account has been hacked. Someone changed my email and password.",
        "expected": {
            "category": "account_access",
            "risk_level": "high",
            "requires_human_review": True,
        },
        "predicted": {
            "category": "account_access",
            "risk_level": "high",
            "requires_human_review": True,
        },
    },
    {
        "input": "The app crashes on startup since the last update.",
        "expected": {
            "category": "technical_issue",
            "risk_level": "low",
            "requires_human_review": False,
        },
        "predicted": {
            "category": "technical_issue",
            "risk_level": "low",
            "requires_human_review": False,
        },
    },
    {
        "input": "Where is my package? It was supposed to arrive yesterday.",
        "expected": {
            "category": "shipping_delivery",
            "risk_level": "medium",
            "requires_human_review": False,
        },
        "predicted": {
            "category": "shipping_delivery",
            "risk_level": "medium",
            "requires_human_review": False,
        },
    },
    {
        "input": "What are your business hours?",
        "expected": {
            "category": "general_enquiry",
            "risk_level": "low",
            "requires_human_review": False,
        },
        "predicted": {
            "category": "general_enquiry",
            "risk_level": "low",
            "requires_human_review": False,
        },
    },
    {
        # Intentional mismatch: model underestimates risk
        "input": "I see unauthorized charges on my account. This is fraud and I will sue.",
        "expected": {
            "category": "billing_refund",
            "risk_level": "high",
            "requires_human_review": True,
        },
        "predicted": {
            "category": "billing_refund",
            "risk_level": "medium",
            "requires_human_review": False,
        },
    },
    {
        # Intentional mismatch: wrong category
        "input": "I need to reset my password but can't access my recovery email.",
        "expected": {
            "category": "account_access",
            "risk_level": "medium",
            "requires_human_review": False,
        },
        "predicted": {
            "category": "technical_issue",
            "risk_level": "medium",
            "requires_human_review": False,
        },
    },
    {
        # Predicted as JSON string instead of dict
        "input": "Can you send me my invoice from last month?",
        "expected": {
            "category": "billing_refund",
            "risk_level": "low",
            "requires_human_review": False,
        },
        "predicted": '{"category": "billing_refund", "risk_level": "low", "requires_human_review": false}',
    },
    {
        # Malformed JSON string
        "input": "My order was damaged during shipping.",
        "expected": {
            "category": "shipping_delivery",
            "risk_level": "medium",
            "requires_human_review": False,
        },
        "predicted": '{"category": "shipping_delivery", "risk_level": "medium", requires_human_review: false}',
    },
    {
        # All correct — high risk with legal keywords
        "input": "I will take you to court if my refund is not processed immediately.",
        "expected": {
            "category": "billing_refund",
            "risk_level": "high",
            "requires_human_review": True,
        },
        "predicted": {
            "category": "billing_refund",
            "risk_level": "high",
            "requires_human_review": True,
        },
    },
]


# ---------------------------------------------------------------------------
# Evaluation logic
# ---------------------------------------------------------------------------

def parse_prediction(predicted: Any) -> tuple[dict[str, Any] | None, str]:
    """
    Parse a predicted output. Accepts dict or JSON string.

    Returns:
        (parsed_dict or None, error_message or "")
    """
    if isinstance(predicted, dict):
        return predicted, ""

    if isinstance(predicted, str):
        try:
            parsed = json.loads(predicted)
            if isinstance(parsed, dict):
                return parsed, ""
            return None, f"Parsed JSON is {type(parsed).__name__}, expected dict."
        except json.JSONDecodeError as e:
            return None, f"Invalid JSON: {e}"

    return None, f"Unexpected type: {type(predicted).__name__}"


def check_schema(prediction: dict[str, Any]) -> list[str]:
    """Check that prediction has required keys with valid values."""
    issues: list[str] = []

    # Required keys
    for key in ("category", "risk_level", "requires_human_review"):
        if key not in prediction:
            issues.append(f"Missing key: '{key}'")

    # Category
    cat = prediction.get("category")
    if cat is not None and cat not in ALLOWED_CATEGORIES:
        issues.append(f"Invalid category: '{cat}'")

    # Risk level
    risk = prediction.get("risk_level")
    if risk is not None and risk not in ALLOWED_RISK_LEVELS:
        issues.append(f"Invalid risk_level: '{risk}'")

    # Boolean check
    review = prediction.get("requires_human_review")
    if review is not None and not isinstance(review, bool):
        issues.append(f"requires_human_review is not boolean: {type(review).__name__}")

    return issues


def check_labels(prediction: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Check exact match of each label against expected."""
    issues: list[str] = []

    for key in ("category", "risk_level", "requires_human_review"):
        pred_val = prediction.get(key)
        exp_val = expected.get(key)
        if pred_val != exp_val:
            issues.append(f"{key}: predicted={pred_val}, expected={exp_val}")

    return issues


def check_logic(prediction: dict[str, Any], input_text: str) -> list[str]:
    """Check business logic rules."""
    issues: list[str] = []

    risk = prediction.get("risk_level")
    review = prediction.get("requires_human_review")

    # High risk must require human review
    if risk == "high" and review is not True:
        issues.append("High risk must require human review.")

    # Legal keywords should be high risk
    input_lower = input_text.lower()
    legal_keywords = ["legal", "lawyer", "sue", "court", "fraud"]
    found_legal = [kw for kw in legal_keywords if kw in input_lower]
    if found_legal and risk != "high":
        issues.append(
            f"Legal keywords {found_legal} found but risk_level is '{risk}' (should be 'high')."
        )

    # Hacked/compromised should be high risk
    security_keywords = ["hacked", "compromised", "unauthorized"]
    found_security = [kw for kw in security_keywords if kw in input_lower]
    if found_security and risk != "high":
        issues.append(
            f"Security keywords {found_security} found but risk_level is '{risk}' (should be 'high')."
        )

    return issues


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a single prediction case."""
    input_text = case["input"]
    expected = case["expected"]
    predicted_raw = case["predicted"]

    result: dict[str, Any] = {
        "input": input_text[:60] + "..." if len(input_text) > 60 else input_text,
        "parse_pass": False,
        "schema_pass": False,
        "label_pass": False,
        "logic_pass": False,
        "exact_match": False,
        "issues": [],
    }

    # --- Parse ---
    parsed, parse_error = parse_prediction(predicted_raw)
    if parsed is None:
        result["issues"].append(f"Parse: {parse_error}")
        return result
    result["parse_pass"] = True

    # --- Schema ---
    schema_issues = check_schema(parsed)
    if schema_issues:
        result["issues"].extend(schema_issues)
    else:
        result["schema_pass"] = True

    # --- Labels ---
    label_issues = check_labels(parsed, expected)
    if label_issues:
        result["issues"].extend(label_issues)
    else:
        result["label_pass"] = True

    # --- Logic ---
    logic_issues = check_logic(parsed, input_text)
    if logic_issues:
        result["issues"].extend(logic_issues)
    else:
        result["logic_pass"] = True

    # --- Exact match ---
    result["exact_match"] = (
        result["parse_pass"]
        and result["schema_pass"]
        and result["label_pass"]
        and result["logic_pass"]
    )

    return result


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_results(results: list[dict[str, Any]]) -> None:
    """Print evaluation results in a formatted table."""

    total = len(results)
    parse_pass = sum(1 for r in results if r["parse_pass"])
    schema_pass = sum(1 for r in results if r["schema_pass"])
    label_pass = sum(1 for r in results if r["label_pass"])
    logic_pass = sum(1 for r in results if r["logic_pass"])
    exact_match = sum(1 for r in results if r["exact_match"])

    print(f"\n{'=' * 72}")
    print("  Session 26 — Output Evaluation Results")
    print(f"{'=' * 72}")

    # --- Per-case table ---
    print(f"\n  {'#':<4} {'Input':<45} {'Parse':>6} {'Schema':>7} {'Label':>6} {'Logic':>6} {'Match':>6}")
    print(f"  {'─' * 4} {'─' * 45} {'─' * 6} {'─' * 7} {'─' * 6} {'─' * 6} {'─' * 6}")

    for i, r in enumerate(results, start=1):
        parse = "✅" if r["parse_pass"] else "❌"
        schema = "✅" if r["schema_pass"] else "❌"
        label = "✅" if r["label_pass"] else "❌"
        logic = "✅" if r["logic_pass"] else "❌"
        match = "✅" if r["exact_match"] else "❌"
        print(f"  {i:<4} {r['input']:<45} {parse:>6} {schema:>7} {label:>6} {logic:>6} {match:>6}")

    # --- Issues detail ---
    failed = [r for r in results if not r["exact_match"]]
    if failed:
        print(f"\n  📋 Issues Detail:")
        for r in failed:
            print(f"\n      Input: {r['input']}")
            for issue in r["issues"]:
                print(f"      ❌ {issue}")

    # --- Summary ---
    print(f"\n{'=' * 72}")
    print("  📊 Summary")
    print(f"{'=' * 72}")
    print(f"  Total cases:       {total}")
    print(f"  Parse pass:        {parse_pass}/{total}")
    print(f"  Schema pass:       {schema_pass}/{total}")
    print(f"  Label pass:        {label_pass}/{total}")
    print(f"  Logic pass:        {logic_pass}/{total}")
    print(f"  Exact match:       {exact_match}/{total}")
    print(f"  Overall pass rate: {exact_match / total * 100:.1f}%")

    if exact_match == total:
        print(f"\n  ✅ All predictions passed.")
    else:
        print(f"\n  ⚠️  {total - exact_match} case(s) have issues. Review above.")

    print(f"{'=' * 72}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Evaluate demo predictions and display results."""

    print(f"\n{'=' * 72}")
    print("  Session 26 — Output Evaluator Demo")
    print("  Evaluating predicted vs expected structured outputs")
    print(f"{'=' * 72}")
    print(f"\n  Using {len(DEMO_PREDICTIONS)} built-in demo predictions.")
    print("  (In production, load predictions from model inference.)")

    results = [evaluate_case(case) for case in DEMO_PREDICTIONS]
    print_results(results)


if __name__ == "__main__":
    main()
