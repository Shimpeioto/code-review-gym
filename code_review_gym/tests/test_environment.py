"""Tests for CodeReviewGym environment."""

import json
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from shared.base import Difficulty
from code_review_gym.environment import CodeReviewGym


@pytest.fixture
def env():
    return CodeReviewGym()


def test_load_tasks(env):
    """Environment loads all static tasks."""
    assert len(env._tasks) == 5


def test_generate_task_easy(env):
    task = env.generate_task(Difficulty.EASY, seed=0)
    assert task.task_id == "cr_001"
    assert task.difficulty == Difficulty.EASY
    assert "issues" not in task.prompt.lower() or "identify" in task.prompt.lower()
    assert len(task.metadata["planted_issues"]) >= 2


def test_generate_task_medium(env):
    task = env.generate_task(Difficulty.MEDIUM, seed=0)
    assert task.difficulty == Difficulty.MEDIUM
    assert len(task.metadata["planted_issues"]) >= 3


def test_generate_task_hard(env):
    task = env.generate_task(Difficulty.HARD, seed=0)
    assert task.difficulty == Difficulty.HARD
    assert len(task.metadata["planted_issues"]) >= 4


def test_generate_task_deterministic(env):
    """Same seed produces same task."""
    t1 = env.generate_task(Difficulty.MEDIUM, seed=42)
    t2 = env.generate_task(Difficulty.MEDIUM, seed=42)
    assert t1.task_id == t2.task_id
    assert t1.prompt == t2.prompt


def test_verify_perfect_review(env):
    """Reference solution scores high."""
    task = env.generate_task(Difficulty.EASY, seed=0)
    ref = env.get_reference_solution(task)
    score = env.verify(task, ref)
    assert score.composite >= 90.0
    assert score.passed is True


def test_verify_empty_output(env):
    """Empty output scores zero."""
    task = env.generate_task(Difficulty.EASY, seed=0)
    score = env.verify(task, "")
    assert score.composite == 0.0
    assert score.passed is False


def test_verify_invalid_json(env):
    """Non-JSON output returns parse error."""
    task = env.generate_task(Difficulty.EASY, seed=0)
    score = env.verify(task, "This is just text, not JSON")
    assert score.composite == 0.0
    assert score.metadata.get("parse_error") is True


def test_verify_no_issues_found(env):
    """Model says no issues — low score."""
    task = env.generate_task(Difficulty.EASY, seed=0)
    score = env.verify(task, json.dumps({"issues": []}))
    assert score.composite == 0.0
    assert score.dimensions["recall"] == 0.0


def test_reference_solution_format(env):
    """Reference solution is valid JSON with correct structure."""
    task = env.generate_task(Difficulty.EASY, seed=0)
    ref = env.get_reference_solution(task)
    data = json.loads(ref)
    assert "issues" in data
    assert len(data["issues"]) == len(task.metadata["planted_issues"])
    for issue in data["issues"]:
        assert "file" in issue
        assert "severity" in issue
        assert "description" in issue


def test_scoring_dimensions(env):
    assert env.get_scoring_dimensions() == {
        "recall": 0.35,
        "precision": 0.25,
        "severity_accuracy": 0.25,
        "explanation_quality": 0.15,
    }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
