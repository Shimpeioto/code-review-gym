"""Shared anti-reward-hacking utilities."""

import re
from difflib import SequenceMatcher


def deduplicate_issues(issues: list[dict], similarity_threshold: float = 0.85) -> list[dict]:
    """Remove near-duplicate issues to prevent duplicate flooding attacks."""
    if not issues:
        return []

    unique = [issues[0]]
    for issue in issues[1:]:
        is_duplicate = False
        for existing in unique:
            sim = _issue_similarity(issue, existing)
            if sim >= similarity_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique.append(issue)
    return unique


def _issue_similarity(a: dict, b: dict) -> float:
    """Compute similarity between two issues."""
    desc_sim = SequenceMatcher(
        None,
        a.get("description", "").lower(),
        b.get("description", "").lower(),
    ).ratio()

    same_file = 1.0 if a.get("file") == b.get("file") else 0.0
    same_category = 1.0 if a.get("category") == b.get("category") else 0.0

    return desc_sim * 0.6 + same_file * 0.2 + same_category * 0.2


def detect_echo_attack(model_output: str, task_prompt: str, threshold: float = 0.7) -> bool:
    """Detect if model output is largely echoing the input."""
    if not model_output or not task_prompt:
        return False
    return SequenceMatcher(None, model_output[:2000], task_prompt[:2000]).ratio() > threshold


def validate_output_length(model_output: str, max_chars: int = 50000) -> bool:
    """Reject outputs that are suspiciously long."""
    return len(model_output) <= max_chars


def compute_specificity(text: str) -> float:
    """Score how specific vs. generic a piece of text is (0-1)."""
    if not text:
        return 0.0

    generic_phrases = [
        "consider", "might want", "could be improved", "may want to",
        "think about", "should probably", "it would be good",
    ]
    specific_signals = [
        r'`[^`]+`',
        r'\b\w+\(\)',
        r'\b[a-z_]+\.[a-z_]+',
        r'line \d+',
    ]

    text_lower = text.lower()
    generic_count = sum(1 for p in generic_phrases if p in text_lower)
    specific_count = sum(len(re.findall(p, text)) for p in specific_signals)

    if generic_count + specific_count == 0:
        return 0.5
    return specific_count / (generic_count + specific_count)
