"""Example: Run CodeReviewGym with a mock model.

Usage:
    python examples/run_code_review.py

To use with a real model (Claude/GPT), replace mock_model with an API call.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from shared.base import Difficulty
from code_review_gym.environment import CodeReviewGym


def mock_model(prompt: str) -> str:
    """A mock model that finds one obvious issue."""
    return json.dumps({
        "issues": [
            {
                "file": "app/routes/users.py",
                "line": 26,
                "severity": "critical",
                "category": "security",
                "description": "SQL injection: user input is interpolated directly into SQL query using f-string",
                "suggestion": "Use parameterized queries instead of f-string interpolation"
            }
        ]
    })


def main():
    env = CodeReviewGym()
    print(f"Loaded {len(env._tasks)} tasks\n")

    for difficulty in [Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD]:
        task = env.generate_task(difficulty, seed=0)

        print(f"--- Task: {task.task_id} ({difficulty.value}) ---")
        print(f"PR: {task.metadata['pr_title']}")
        print(f"Planted issues: {len(task.metadata['planted_issues'])}")

        # Run mock model
        model_output = mock_model(task.prompt)

        # Score
        score = env.verify(task, model_output)
        print(f"Composite: {score.composite:.1f}/100 ({'PASS' if score.passed else 'FAIL'})")
        print(f"  Recall: {score.dimensions['recall']:.0%}")
        print(f"  Precision: {score.dimensions['precision']:.0%}")
        print(f"  Severity: {score.dimensions['severity_accuracy']:.0%}")
        print(f"  Explanation: {score.dimensions['explanation_quality']:.0%}")
        print(f"  Feedback: {score.feedback}")
        print()

    # Show reference solution for easy task
    task = env.generate_task(Difficulty.EASY, seed=0)
    ref = env.get_reference_solution(task)
    print("--- Reference Solution (Easy) ---")
    print(ref)
    print()

    # Score reference solution
    ref_score = env.verify(task, ref)
    print(f"Reference score: {ref_score.composite:.1f}/100")


if __name__ == "__main__":
    main()
