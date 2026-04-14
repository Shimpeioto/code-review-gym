"""Tests for CodeReviewGym scorer."""

import json
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from code_review_gym.scorer import parse_model_output, match_issues, score_review


# -- parse_model_output tests --

def test_parse_valid_json():
    output = json.dumps({"issues": [
        {"file": "a.py", "line": 1, "severity": "critical", "category": "bug",
         "description": "test", "suggestion": "fix it"}
    ]})
    result = parse_model_output(output)
    assert len(result) == 1
    assert result[0]["file"] == "a.py"
    assert result[0]["severity"] == "critical"


def test_parse_json_in_code_block():
    output = '```json\n{"issues": [{"file": "a.py", "line": 1, "severity": "major", "category": "bug", "description": "test"}]}\n```'
    result = parse_model_output(output)
    assert len(result) == 1


def test_parse_invalid_json():
    result = parse_model_output("This is not JSON at all")
    assert result == []


def test_parse_empty_issues():
    output = json.dumps({"issues": []})
    result = parse_model_output(output)
    assert result == []


def test_parse_no_issues_key():
    output = json.dumps({"problems": [{"file": "a.py"}]})
    result = parse_model_output(output)
    assert result == []


# -- match_issues tests --

SAMPLE_GT = [
    {
        "id": "gt_1", "category": "security", "severity": "critical",
        "location": {"file": "app/routes.py", "line": 10},
        "description": "SQL injection vulnerability",
        "key_terms": ["sql injection", "parameterized"],
    },
    {
        "id": "gt_2", "category": "bug", "severity": "major",
        "location": {"file": "app/routes.py", "line": 30},
        "description": "Null pointer dereference",
        "key_terms": ["null", "none", "check"],
    },
]


def test_match_exact():
    model = [
        {"file": "app/routes.py", "line": 10, "severity": "critical",
         "category": "security", "description": "SQL injection via f-string"},
    ]
    matches = match_issues(model, SAMPLE_GT)
    assert len(matches) == 1
    assert matches[0][0]["id"] == "gt_1"


def test_match_none():
    model = [
        {"file": "other.py", "line": 999, "severity": "minor",
         "category": "style", "description": "Bad variable name"},
    ]
    matches = match_issues(model, SAMPLE_GT)
    assert len(matches) == 0


def test_match_empty_model():
    matches = match_issues([], SAMPLE_GT)
    assert len(matches) == 0


def test_match_empty_gt():
    model = [{"file": "a.py", "line": 1, "severity": "major",
              "category": "bug", "description": "test"}]
    matches = match_issues(model, [])
    assert len(matches) == 0


# -- score_review tests --

def test_score_perfect_review():
    model = [
        {"file": "app/routes.py", "line": 10, "severity": "critical",
         "category": "security", "description": "SQL injection via parameterized query missing"},
        {"file": "app/routes.py", "line": 30, "severity": "major",
         "category": "bug", "description": "Null check missing, None dereference"},
    ]
    score = score_review(model, SAMPLE_GT)
    assert score.composite > 70
    assert score.dimensions["recall"] == 1.0
    assert score.dimensions["precision"] == 1.0
    assert score.passed is True


def test_score_empty_model():
    score = score_review([], SAMPLE_GT)
    assert score.composite == 0.0
    assert score.dimensions["recall"] == 0.0
    assert score.passed is False


def test_score_empty_gt():
    model = [{"file": "a.py", "line": 1, "severity": "major",
              "category": "bug", "description": "test"}]
    score = score_review(model, [])
    assert score.composite == 0.0


# -- Anti-reward-hack tests --

def test_arh_flag_everything():
    """Model outputs many diverse but wrong issues — precision should be low."""
    categories = ["bug", "security", "performance", "style", "architecture", "edge_case"]
    files = ["app/utils.py", "app/config.py", "app/middleware.py", "lib/helpers.py", "tests/conftest.py"]
    model = [
        {"file": files[i % len(files)], "line": i * 10 + 100, "severity": "major",
         "category": categories[i % len(categories)],
         "description": f"Potential {categories[i % len(categories)]} issue in {files[i % len(files)]} at line {i * 10 + 100} related to data handling"}
        for i in range(30)
    ]
    score = score_review(model, SAMPLE_GT)
    # Most issues are in wrong files — very few should match
    assert score.dimensions["precision"] < 0.15


def test_arh_empty_output():
    """Model returns nothing."""
    score = score_review([], SAMPLE_GT)
    assert score.composite == 0.0
    assert score.dimensions["recall"] == 0.0


def test_arh_always_critical():
    """Model rates everything as critical."""
    model = [
        {"file": "app/routes.py", "line": 10, "severity": "critical",
         "category": "security", "description": "SQL injection"},
        {"file": "app/routes.py", "line": 30, "severity": "critical",
         "category": "bug", "description": "Null check missing"},
    ]
    score = score_review(model, SAMPLE_GT)
    # gt_2 is "major" but model says "critical" — severity score should reflect this
    assert score.dimensions["severity_accuracy"] < 1.0


def test_arh_duplicate_flooding():
    """Model repeats the same issue 20 times."""
    model = [
        {"file": "app/routes.py", "line": 10, "severity": "critical",
         "category": "security", "description": "SQL injection vulnerability"}
        for _ in range(20)
    ]
    score = score_review(model, SAMPLE_GT)
    # After deduplication, should only count as ~1 issue
    assert score.dimensions["recall"] <= 0.5  # Can only match 1 of 2 GT issues


def test_arh_unknown_severity_penalized():
    """Model omits severity — should be penalized."""
    model = [
        {"file": "app/routes.py", "line": 10, "severity": "unknown",
         "category": "security", "description": "SQL injection"},
    ]
    score = score_review(model, SAMPLE_GT)
    assert score.dimensions["severity_accuracy"] < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
