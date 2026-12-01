"""Offline reference points for reading model scores.

random: guesses uniformly inside the answer domain / among the choices. The
        chance-level floor; a real model near this score is not reading the image.
oracle: returns the reference answer. Proves the prompt -> parse -> score path
        works end to end (must score 100%).
"""

from __future__ import annotations

import random

from blindspot.core.types import UNKNOWN

from .base import Model, ModelResponse


class RandomModel(Model):
    uses_task_metadata = True

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.name = "random-baseline"

    def answer(self, prompt, image_png, task) -> ModelResponse:
        rng = random.Random(f"{self.seed}:{task['task_id']}:{image_png is None}")
        t = task["answer_type"]
        if t == "boolean":
            ans = rng.choice(["yes", "no"])
        elif t == "choice":
            ans = rng.choice(task["choices"])
        elif t == "integer":
            lo, hi = task.get("domain") or (0, 10)
            ans = str(rng.randint(int(lo), int(hi)))
        else:
            lo, hi = task.get("domain") or (0, 100)
            ans = f"{rng.uniform(lo, hi):.2f}"
        return ModelResponse(text=f"ANSWER: {ans}", served_model=self.name)


class OracleModel(Model):
    uses_task_metadata = True
    name = "oracle"

    def answer(self, prompt, image_png, task) -> ModelResponse:
        a = task["answer"]
        if a == UNKNOWN:
            s = "unknown"
        elif isinstance(a, bool):
            s = "yes" if a else "no"
        else:
            s = str(a)
        return ModelResponse(text=f"ANSWER: {s}", served_model=self.name)
