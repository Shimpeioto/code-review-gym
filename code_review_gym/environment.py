"""CodeReviewGym: RL environment for code review judgment.

The model reviews a pull request containing planted issues.
The verifier scores whether the model identifies the correct issues,
avoids false positives, and provides accurate severity ratings.
"""

import json
from pathlib import Path

from shared.base import RLEnvironment, Task, Score, Difficulty
from code_review_gym.scorer import parse_model_output, score_review


TASKS_DIR = Path(__file__).parent / "tasks" / "static"

REVIEW_PROMPT_TEMPLATE = """You are reviewing a pull request. Examine the code changes carefully and identify any issues.

Respond with a JSON object containing an "issues" array. Each issue must have:
- "file": the file path
- "line": the line number
- "severity": "critical", "major", or "minor"
- "category": "bug", "security", "architecture", "performance", "style", or "edge_case"
- "description": what the issue is and why it matters
- "suggestion": how to fix it

If you find no issues, respond with: {{"issues": []}}

## Pull Request

**Title**: {pr_title}
**Description**: {pr_description}

## Changed Files

{diff}

## Context Files

{context_files}
"""


class CodeReviewGym(RLEnvironment):
    """RL environment for evaluating code review judgment."""

    def __init__(self, tasks_dir: Path | None = None):
        self._tasks_dir = tasks_dir or TASKS_DIR
        self._tasks = self._load_tasks()

    def _load_tasks(self) -> list[dict]:
        """Load all static task definitions."""
        tasks = []
        for task_file in sorted(self._tasks_dir.glob("*.json")):
            with open(task_file) as f:
                tasks.append(json.load(f))
        return tasks

    def generate_task(self, difficulty: Difficulty, seed: int | None = None) -> Task:
        """Return a task matching the requested difficulty.

        For static tasks, uses seed to select deterministically from available tasks.
        """
        matching = [t for t in self._tasks if t.get("difficulty") == difficulty.value]
        if not matching:
            matching = self._tasks

        if not matching:
            raise ValueError("No tasks available. Check tasks directory.")

        idx = (seed or 0) % len(matching)
        task_data = matching[idx]

        # Build the prompt
        diff_text = task_data.get("diff", "")
        context_text = ""
        for path, content in task_data.get("context", {}).get("files", {}).items():
            context_text += f"### {path}\n```\n{content}\n```\n\n"

        prompt = REVIEW_PROMPT_TEMPLATE.format(
            pr_title=task_data.get("pr_title", "Code changes"),
            pr_description=task_data.get("pr_description", ""),
            diff=diff_text,
            context_files=context_text or "No additional context files.",
        )

        return Task(
            task_id=task_data["task_id"],
            difficulty=difficulty,
            prompt=prompt,
            context=task_data.get("context", {}),
            metadata={
                "planted_issues": task_data.get("planted_issues", []),
                "pr_title": task_data.get("pr_title", ""),
            },
        )

    def verify(self, task: Task, model_output: str) -> Score:
        """Score a model's code review output against ground truth."""
        model_issues = parse_model_output(model_output)
        ground_truth = task.metadata.get("planted_issues", [])

        if not model_issues and model_output.strip():
            # Model produced output but we couldn't parse it
            return Score(
                composite=0.0,
                passed=False,
                dimensions={d: 0.0 for d in self.get_scoring_dimensions()},
                feedback="Could not parse model output as JSON. Expected {\"issues\": [...]}.",
                metadata={"parse_error": True},
            )

        return score_review(model_issues, ground_truth)

    def get_reference_solution(self, task: Task) -> str:
        """Return a perfect review that catches all planted issues."""
        issues = []
        for planted in task.metadata.get("planted_issues", []):
            issues.append({
                "file": planted.get("location", {}).get("file", ""),
                "line": planted.get("location", {}).get("line", 0),
                "severity": planted.get("severity", "major"),
                "category": planted.get("category", "bug"),
                "description": planted.get("description", ""),
                "suggestion": planted.get("fix_suggestion", "Fix this issue."),
            })
        return json.dumps({"issues": issues}, indent=2)

    def get_scoring_dimensions(self) -> dict[str, float]:
        return {
            "recall": 0.35,
            "precision": 0.25,
            "severity_accuracy": 0.25,
            "explanation_quality": 0.15,
        }
