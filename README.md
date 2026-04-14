# Human Data RL Environments

Production-quality RL environments for training AI models on **code review judgment** — the ability to evaluate, critique, and identify issues in code, not just generate it.

## Why Code Review Judgment?

Existing RL environments test code generation (write code that passes tests). None test whether a model can review code like an experienced engineer: identifying bugs, security issues, architecture problems, and edge cases with correct severity calibration.

This is the capability most resistant to synthetic data — and the one AI coding tools (Cursor, Replit, GitHub Copilot, Codeium) need most.

## Environments

### CodeReviewGym

The model reviews a pull request containing planted issues. The verifier scores whether the model correctly identifies the issues, avoids hallucinating non-issues, calibrates severity accurately, and provides useful explanations.

**Scoring dimensions** (4, weighted):

| Dimension | Weight | What it measures |
|-----------|--------|-----------------|
| Recall | 35% | Did the model find the planted issues? |
| Precision | 25% | Did the model avoid hallucinating non-issues? |
| Severity Accuracy | 25% | Did the model rate severity correctly? |
| Explanation Quality | 15% | Is the explanation technically accurate and specific? |

**5 static tasks** across difficulty levels:

| Task | Difficulty | Issues | Theme |
|------|-----------|--------|-------|
| SQL Injection | Easy | 3 | Basic security + performance |
| Race Condition | Medium | 4 | Concurrency + architecture |
| Auth Bypass | Hard | 5 | Authorization + mass assignment |
| File Upload | Medium | 4 | IDOR + validation |
| API Key Leak | Hard | 5 | Secrets + webhook handling |

**Anti-reward-hacking measures**:
- Deduplication prevents duplicate flooding
- Precision scoring penalizes hallucinated issues
- Unknown severity is penalized (not defaulted to major)
- JSON output required (prevents format injection)

### BugHuntArena (Coming Soon)

Multi-file debugging with minimality scoring.

### RefactorRing (Coming Soon)

Refactoring quality verification beyond test-passing.

## Quick Start

```bash
# Run tests
python -m pytest code_review_gym/tests/ -v

# Run example
python examples/run_code_review.py
```

## API

```python
from shared.base import Difficulty
from code_review_gym import CodeReviewGym

env = CodeReviewGym()
task = env.generate_task(Difficulty.MEDIUM, seed=42)

# Send task.prompt to your model, get response
model_output = your_model(task.prompt)

# Score the response
score = env.verify(task, model_output)
print(f"Score: {score.composite}/100")
print(f"Recall: {score.dimensions['recall']:.0%}")
```

Model output must be JSON:
```json
{
  "issues": [
    {
      "file": "app/routes.py",
      "line": 42,
      "severity": "critical",
      "category": "security",
      "description": "SQL injection via f-string interpolation",
      "suggestion": "Use parameterized queries"
    }
  ]
}
```

## Commission Custom Environments

We build custom RL environments for AI labs and coding companies. Specializing in judgment-focused environments (code review, refactoring, architecture) where verifier design is harder than standard generation tasks.

Contact: [your email]

## License

MIT
