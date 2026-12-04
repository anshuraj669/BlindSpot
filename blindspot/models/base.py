from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


# One system prompt for every provider, so models are compared under identical instructions.
SYSTEM_PROMPT = ("You are being evaluated on reading images precisely. Look carefully at the image, "
                 "think as needed, then give your final answer in the requested format.")


class ModelError(Exception):
    """A request failed (network, rate limit, refusal...). The task is recorded
    as an error and excluded from accuracy, not silently scored as wrong."""


class FatalModelError(ModelError):
    """Misconfiguration (e.g. missing credentials): abort the whole run."""


@dataclass
class ModelResponse:
    text: str
    served_model: str = ""       # which model actually produced the answer
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)


class Model(ABC):
    name: str = "model"
    uses_task_metadata = False   # True only for baselines that peek at answer type/choices

    @abstractmethod
    def answer(self, prompt: str, image_png: bytes | None, task: dict) -> ModelResponse:
        """Answer one task. Real models must use only `prompt` and `image_png`."""
