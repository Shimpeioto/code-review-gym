"""Base classes for all RL environments."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


@dataclass
class Task:
    """A single task instance for the model to attempt."""

    task_id: str
    difficulty: Difficulty
    prompt: str
    context: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    """The result of verifying a model's output."""

    composite: float
    passed: bool
    dimensions: dict[str, float]
    feedback: str
    metadata: dict[str, Any] = field(default_factory=dict)


class RLEnvironment(ABC):
    """Base class for all RL environments."""

    @abstractmethod
    def generate_task(self, difficulty: Difficulty, seed: int | None = None) -> Task:
        ...

    @abstractmethod
    def verify(self, task: Task, model_output: str) -> Score:
        ...

    @abstractmethod
    def get_reference_solution(self, task: Task) -> str:
        ...

    def get_scoring_dimensions(self) -> dict[str, float]:
        return {}

    def get_metadata(self) -> dict[str, Any]:
        return {
            "name": self.__class__.__name__,
            "version": "1.0.0",
            "domain": "code",
            "scoring_dimensions": list(self.get_scoring_dimensions().keys()),
        }
