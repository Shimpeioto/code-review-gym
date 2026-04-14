"""Scoring logic for CodeReviewGym.

Scores model code review output against ground truth planted issues
across 4 dimensions: Recall, Precision, Severity Accuracy, Explanation Quality.
"""

import json
import re
from difflib import SequenceMatcher

from shared.anti_hack import deduplicate_issues, compute_specificity
from shared.base import Score


SEVERITY_MAP = {"critical": 3, "major": 2, "minor": 1}

DIMENSION_WEIGHTS = {
    "recall": 0.35,
    "precision": 0.25,
    "severity_accuracy": 0.25,
    "explanation_quality": 0.15,
}


def parse_model_output(raw_output: str) -> list[dict]:
    """Parse model output. Expects JSON with an 'issues' array.

    Returns list of dicts with: file, line, severity, category, description, suggestion.
    Returns empty list if output is not valid JSON.
    """
    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError:
        # Try to extract JSON from markdown code blocks
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_output, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
            except json.JSONDecodeError:
                return []
        else:
            return []

    issues = data.get("issues", [])
    if not isinstance(issues, list):
        return []

    parsed = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        parsed.append({
            "file": issue.get("file"),
            "line": issue.get("line"),
            "severity": str(issue.get("severity", "unknown")).lower(),
            "category": str(issue.get("category", "unknown")).lower(),
            "description": str(issue.get("description", "")),
            "suggestion": issue.get("suggestion"),
        })
    return parsed


def match_issues(
    model_issues: list[dict],
    ground_truth: list[dict],
    threshold: float = 0.4,
) -> list[tuple[dict, dict, float]]:
    """Match model issues to ground truth using greedy best-match.

    Returns list of (ground_truth_issue, model_issue, match_score) tuples.
    """
    if not model_issues or not ground_truth:
        return []

    # Compute all pairwise scores
    scores = []
    for gi, gt in enumerate(ground_truth):
        for mi, model in enumerate(model_issues):
            score = _compute_match_score(gt, model)
            if score >= threshold:
                scores.append((score, gi, mi))

    # Greedy assignment (highest score first, each GT and model issue used once)
    scores.sort(reverse=True)
    used_gt = set()
    used_model = set()
    matches = []

    for score, gi, mi in scores:
        if gi in used_gt or mi in used_model:
            continue
        matches.append((ground_truth[gi], model_issues[mi], score))
        used_gt.add(gi)
        used_model.add(mi)

    return matches


def _compute_match_score(gt: dict, model: dict) -> float:
    """Compute match score between a ground truth and model issue."""
    # File match (0.30)
    file_score = 0.0
    gt_file = gt.get("location", {}).get("file", "")
    model_file = model.get("file") or ""
    if gt_file and model_file:
        if gt_file == model_file:
            file_score = 1.0
        elif gt_file.split("/")[-1] == model_file.split("/")[-1]:
            file_score = 0.8

    # Line proximity — smooth decay (0.30)
    line_score = 0.0
    gt_line = gt.get("location", {}).get("line")
    model_line = model.get("line")
    if gt_line is not None and model_line is not None:
        distance = abs(gt_line - model_line)
        tolerance = 30
        line_score = max(0.0, 1.0 - distance / tolerance)

    # Category match (0.20)
    category_score = 0.0
    gt_cat = gt.get("category", "").lower()
    model_cat = model.get("category", "").lower()
    if gt_cat and model_cat:
        if gt_cat == model_cat:
            category_score = 1.0
        elif _categories_related(gt_cat, model_cat):
            category_score = 0.5

    # Semantic similarity (0.20)
    gt_desc = gt.get("description", "")
    model_desc = model.get("description", "")
    key_terms = gt.get("key_terms", [])
    semantic_score = _compute_semantic_similarity(gt_desc, model_desc, key_terms)

    return (
        file_score * 0.30
        + line_score * 0.30
        + category_score * 0.20
        + semantic_score * 0.20
    )


def _categories_related(a: str, b: str) -> bool:
    """Check if two categories are related."""
    related_pairs = [
        {"bug", "edge_case"},
        {"security", "bug"},
        {"architecture", "performance"},
    ]
    pair = {a, b}
    return any(pair == rp for rp in related_pairs)


def _compute_semantic_similarity(
    gt_desc: str, model_desc: str, key_terms: list[str]
) -> float:
    """Compute semantic similarity using key terms + sequence matching."""
    if not gt_desc or not model_desc:
        return 0.0

    model_lower = model_desc.lower()

    # Key terms score (0.6 weight)
    if key_terms:
        found = sum(1 for term in key_terms if term.lower() in model_lower)
        key_term_score = found / len(key_terms)
    else:
        key_term_score = 0.0

    # Sequence similarity (0.4 weight)
    seq_score = SequenceMatcher(None, gt_desc.lower()[:500], model_lower[:500]).ratio()

    return key_term_score * 0.6 + seq_score * 0.4


def score_review(model_issues: list[dict], ground_truth: list[dict]) -> Score:
    """Score a model's code review against ground truth.

    Returns Score with composite (0-100) and per-dimension breakdown.
    """
    if not ground_truth:
        return Score(
            composite=0.0,
            passed=False,
            dimensions={d: 0.0 for d in DIMENSION_WEIGHTS},
            feedback="No ground truth issues for this task.",
            metadata={"matches": 0, "total_ground_truth": 0},
        )

    # Deduplicate model issues
    model_issues = deduplicate_issues(model_issues, similarity_threshold=0.85)

    # Match
    matches = match_issues(model_issues, ground_truth, threshold=0.4)

    # 1. RECALL
    recall = len(matches) / len(ground_truth)

    # 2. PRECISION
    precision = len(matches) / max(len(model_issues), 1)

    # 3. SEVERITY ACCURACY
    if not matches:
        severity_score = 0.0
    else:
        severity_diffs = []
        for gt_issue, model_issue, _ in matches:
            gt_sev_str = gt_issue.get("severity", "major")
            if gt_sev_str not in SEVERITY_MAP:
                raise ValueError(
                    f"Invalid ground truth severity: '{gt_sev_str}'. "
                    f"Must be one of: {list(SEVERITY_MAP.keys())}"
                )
            gt_sev = SEVERITY_MAP[gt_sev_str]
            model_sev = SEVERITY_MAP.get(model_issue.get("severity", ""), 0)
            severity_diffs.append(abs(gt_sev - model_sev))
        severity_score = max(0.0, 1.0 - sum(severity_diffs) / (2 * len(severity_diffs)))

    # 4. EXPLANATION QUALITY
    if not matches:
        explanation_score = 0.0
    else:
        exp_scores = []
        for gt_issue, model_issue, _ in matches:
            model_desc = model_issue.get("description", "").lower()

            # Root cause mentioned (0.4)
            root_cause = gt_issue.get("root_cause", "")
            if root_cause:
                rc_words = set(root_cause.lower().split())
                overlap = len(rc_words & set(model_desc.split()))
                rc_score = min(overlap / max(len(rc_words), 1), 1.0)
            else:
                rc_score = 0.0

            # Key terms (0.3)
            key_terms = gt_issue.get("key_terms", [])
            if key_terms:
                found = sum(1 for t in key_terms if t.lower() in model_desc)
                kt_score = found / len(key_terms)
            else:
                kt_score = 0.0

            # Specificity (0.3)
            spec_score = compute_specificity(model_issue.get("description", ""))

            exp_scores.append(rc_score * 0.4 + kt_score * 0.3 + spec_score * 0.3)

        explanation_score = sum(exp_scores) / len(exp_scores)

    # Composite
    dimensions = {
        "recall": recall,
        "precision": precision,
        "severity_accuracy": severity_score,
        "explanation_quality": explanation_score,
    }

    composite = sum(dimensions[d] * w for d, w in DIMENSION_WEIGHTS.items()) * 100

    # Feedback
    feedback_parts = []
    if recall < 0.5:
        feedback_parts.append(f"Low recall ({recall:.0%}): missed {len(ground_truth) - len(matches)}/{len(ground_truth)} issues.")
    if precision < 0.5:
        false_positives = len(model_issues) - len(matches)
        feedback_parts.append(f"Low precision ({precision:.0%}): {false_positives} false positive(s).")
    if severity_score < 0.5 and matches:
        feedback_parts.append(f"Poor severity calibration ({severity_score:.0%}).")
    if not feedback_parts:
        feedback_parts.append(f"Good review. Caught {len(matches)}/{len(ground_truth)} issues.")

    return Score(
        composite=round(composite, 2),
        passed=composite >= 50.0,
        dimensions=dimensions,
        feedback=" ".join(feedback_parts),
        metadata={
            "matches": len(matches),
            "total_ground_truth": len(ground_truth),
            "total_model_issues": len(model_issues),
        },
    )
