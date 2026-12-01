"""Core data types shared by every image family."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from PIL import Image

UNKNOWN = "unknown"  # reference answer when the image deliberately lacks the evidence

ANSWER_TYPES = ("number", "integer", "choice", "boolean")


@dataclass
class Question:
    """A question about one scene, with an answer computed from the scene data.

    tolerance:  max absolute error accepted for number answers.
    margin:     how far the true answer is from the nearest decision boundary
                (e.g. gap between the top two bars). Validation requires
                margin >= min_margin so every task has exactly one right answer.
    domain:     plausible answer range, used by the random baseline.
    """

    qtype: str
    text: str
    answer: Any
    answer_type: str
    skills: list[str]
    tolerance: float = 0.0
    choices: list[str] | None = None
    domain: tuple[float, float] | None = None
    margin: float | None = None
    min_margin: float | None = None
    meta: dict = field(default_factory=dict)

    @property
    def answerable(self) -> bool:
        return self.answer != UNKNOWN

    def to_dict(self) -> dict:
        d = asdict(self)
        d["answerable"] = self.answerable
        return d


@dataclass
class RenderResult:
    """Output of a family renderer.

    image: the rendered image before generic degradation (blur/noise/rotation).
    meta:  pixel-level facts the renderer knows (element positions, font sizes)
           that the family's verifier uses to re-check the image independently.
    """

    image: Image.Image
    meta: dict


@dataclass
class Check:
    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
