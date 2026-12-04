"""Plug-in interface for image families, plus the family registry.

To add a new image family, subclass `Family`, implement the four methods and
decorate the class with `@register`. Everything else (difficulty sampling,
degradation, validation, task packaging, evaluation, reporting) is generic.
"""

from __future__ import annotations

import hashlib
import random
from abc import ABC, abstractmethod

from .types import Check, Question, RenderResult

# Difficulty axes every family gets for free; applied by blindspot.core.augment.
COMMON_AXES: dict[str, list] = {
    "degradation": ["none", "low", "high"],
    "rotation": [0, 8, 20],
}


def coin(rng: random.Random, key: str) -> bool:
    """A yes/no choice that decides a boolean answer.

    With a plain Random this is a fair coin. When the generator attaches a
    `balance_key = (*salt, slot)` to the rng, answers are stratified instead:
    of each pair of consecutive scenes (slots 2k, 2k+1) exactly one gets True,
    and which one is randomised per pair, so yes/no stays balanced even in
    small runs without the answer following scene-index parity (which would
    line up with difficulty levels in a sweep). One draw from rng is always
    consumed so the rest of the sequence is the same either way.
    """
    fair = rng.random() < 0.5
    bk = getattr(rng, "balance_key", None)
    if bk is None:
        return fair
    *salt, slot = bk
    h = hashlib.sha256(":".join(map(str, [*salt, key, slot // 2])).encode()).digest()
    return bool((slot % 2) ^ (h[0] & 1))


class Family(ABC):
    name: str = ""
    version: str = "1"
    title: str = ""
    application: str = ""  # real-world use case this family represents
    why_errors_matter: str = ""

    # Family-specific difficulty axes. Levels are ordered easiest -> hardest.
    axes: dict[str, list] = {}
    # Optional sampling weights per axis (same length as levels).
    axis_weights: dict[str, list[float]] = {}
    use_common_axes: bool = True

    def all_axes(self) -> dict[str, list]:
        axes = dict(self.axes)
        if self.use_common_axes:
            axes.update(COMMON_AXES)
        return axes

    def default_difficulty(self) -> dict:
        return {k: v[0] for k, v in self.all_axes().items()}

    def sample_difficulty(self, rng: random.Random) -> dict:
        out = {}
        for axis, levels in self.all_axes().items():
            weights = self.axis_weights.get(axis)
            out[axis] = rng.choices(levels, weights=weights)[0]
        return out

    @abstractmethod
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        """Return the ground-truth scene as plain JSON-serialisable data."""

    @abstractmethod
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        """Draw the scene. style_rng controls cosmetic choices only (colours,
        fonts, layout jitter) and must never change any answer."""

    @abstractmethod
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        """Questions whose answers are computed from the scene data alone."""

    def target_box(self, scene: dict, question: Question, render: RenderResult):
        """Optional: the box (x0, y0, x1, y1) in the rendered image (before degradation) holding the
        evidence a question is about, e.g. the gauge or table row it names. Used by the grounding
        probe ("where did you look?"). Return None when a question has no single location."""
        return None

    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Independent pixel-level checks that the image shows what the scene
        data says. Should not reuse the drawing code path."""
        return []


_REGISTRY: dict[str, type[Family]] = {}


def register(cls: type[Family]) -> type[Family]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} must set a name")
    _REGISTRY[cls.name] = cls
    return cls


def get_family(name: str) -> Family:
    _load_builtin()
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"unknown family {name!r}; available: {', '.join(sorted(_REGISTRY))}") from None


def list_families() -> list[Family]:
    _load_builtin()
    return [cls() for _, cls in sorted(_REGISTRY.items())]


def _load_builtin() -> None:
    # Importing the package registers the built-in families.
    import blindspot.families  # noqa: F401
