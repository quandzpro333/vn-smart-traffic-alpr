"""Evaluation metrics (Exact Match, CER, Valid Format Rate) and ablation table formatting."""

from __future__ import annotations

import re


def _norm_plate_str(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr_row = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr_row.append(
                min(
                    curr_row[j - 1] + 1,      # insertion
                    prev_row[j] + 1,          # deletion
                    prev_row[j - 1] + cost,   # substitution
                )
            )
        prev_row = curr_row
    return prev_row[-1]


def compute_cer(predictions: list[str], ground_truths: list[str]) -> float:
    """Compute Character Error Rate (CER) across prediction/ground-truth pairs."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length.")
    total_edits = 0
    total_chars = 0
    for pred, gt in zip(predictions, ground_truths):
        p_norm = _norm_plate_str(pred)
        g_norm = _norm_plate_str(gt)
        total_edits += levenshtein_distance(p_norm, g_norm)
        total_chars += len(g_norm)
    if total_chars == 0:
        return 0.0
    return total_edits / total_chars


def evaluate_predictions(
    predictions: list[str],
    ground_truths: list[str],
    valid_flags: list[bool] | None = None,
) -> dict[str, float]:
    """Compute Exact Match Accuracy, CER, Char Accuracy, and optional Valid Format Rate."""
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length.")

    total = len(ground_truths)
    if total == 0:
        return {
            "total": 0.0,
            "exact_match_accuracy": 0.0,
            "cer": 0.0,
            "char_accuracy": 0.0,
            "valid_format_rate": 0.0,
        }

    exact_matches = sum(
        1 for p, g in zip(predictions, ground_truths) if _norm_plate_str(p) == _norm_plate_str(g)
    )
    cer = compute_cer(predictions, ground_truths)
    char_acc = max(0.0, 1.0 - cer)

    result = {
        "total": float(total),
        "exact_match_accuracy": exact_matches / total,
        "cer": cer,
        "char_accuracy": char_acc,
    }
    if valid_flags is not None:
        result["valid_format_rate"] = sum(1 for v in valid_flags if v) / total
    else:
        result["valid_format_rate"] = 0.0
    return result


def format_ablation_markdown(rows: list[dict]) -> str:
    """Format ablation experiment results into a thesis-ready Markdown table."""
    lines = [
        "| Phương pháp (Ablation) | Số mẫu | Exact Match (%) | Char Accuracy (%) | CER | Valid Format (%) | Latency TB (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['experiment']} "
            f"| {int(row.get('total', 0))} "
            f"| {row.get('exact_match_accuracy', 0.0) * 100:.2f}% "
            f"| {row.get('char_accuracy', 0.0) * 100:.2f}% "
            f"| {row.get('cer', 0.0):.4f} "
            f"| {row.get('valid_format_rate', 0.0) * 100:.2f}% "
            f"| {row.get('avg_latency_ms', 0.0):.1f} |"
        )
    return "\n".join(lines)
