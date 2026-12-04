"""Generic image degradations that mimic real capture conditions.

Applied after the family renderer, driven by the common difficulty axes
(`degradation`, `rotation`). Parameters are kept conservative so that the
evidence needed to answer stays visible at every level.
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DEGRADATION = {
    "none": None,
    "low": {"blur": 0.5, "noise": 5.0, "jpeg": 75, "glare": 0.0, "jitter": 0.05},
    "high": {"blur": 0.9, "noise": 11.0, "jpeg": 45, "glare": 0.35, "jitter": 0.12},
}


def apply(img: Image.Image, difficulty: dict, rng: random.Random, bg=(255, 255, 255)) -> Image.Image:
    return apply_with_angle(img, difficulty, rng, bg)[0]


def apply_with_angle(img: Image.Image, difficulty: dict, rng: random.Random,
                     bg=(255, 255, 255)) -> tuple[Image.Image, float]:
    """Like apply(), also returning the signed rotation (degrees, counter-clockwise) that was used,
    so positions in the rendered image can be mapped into the final one (see map_box)."""
    img = img.convert("RGB")
    params = DEGRADATION.get(difficulty.get("degradation", "none"))
    if params:
        img = _degrade(img, params, rng)
    angle = difficulty.get("rotation", 0) or 0
    signed = 0.0
    if angle:
        sign = rng.choice([-1, 1])
        signed = float(sign * angle)
        img = img.rotate(signed, resample=Image.BICUBIC, expand=True, fillcolor=bg)
    return img, signed


def map_box(box, size: tuple[int, int], angle: float, final_size: tuple[int, int]) -> list[float]:
    """Map a box (x0, y0, x1, y1) in the rendered image into the final image after a rotation by
    `angle` degrees with expand=True, returned as fractions [0-1] of the final width/height."""
    w, h = size
    fw, fh = final_size
    a = math.radians(angle)
    cos, sin = math.cos(a), math.sin(a)
    xs, ys = [], []
    x0, y0, x1, y1 = box
    for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        dx, dy = x - w / 2, y - h / 2
        # counter-clockwise on screen (y points down)
        xs.append(cos * dx + sin * dy + fw / 2)
        ys.append(-sin * dx + cos * dy + fh / 2)
    clamp = lambda v: round(min(1.0, max(0.0, v)), 4)  # noqa: E731
    return [clamp(min(xs) / fw), clamp(min(ys) / fh), clamp(max(xs) / fw), clamp(max(ys) / fh)]


def _degrade(img: Image.Image, p: dict, rng: random.Random) -> Image.Image:
    j = p["jitter"]
    img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-j, j))
    img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-j, j))
    if p["glare"]:
        img = _glare(img, p["glare"], rng)
    img = img.filter(ImageFilter.GaussianBlur(p["blur"]))
    arr = np.asarray(img).astype(np.float32)
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, p["noise"], arr.shape)
    img = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=p["jpeg"])
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _glare(img: Image.Image, strength: float, rng: random.Random) -> Image.Image:
    """Soft specular highlight, like light reflecting off glass or a screen."""
    w, h = img.size
    cx, cy = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
    radius = rng.uniform(0.15, 0.3) * max(w, h)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / radius
    mask = np.clip(1 - d, 0, 1) ** 2 * strength
    arr = np.asarray(img).astype(np.float32)
    arr = arr * (1 - mask[..., None]) + 255 * mask[..., None]
    return Image.fromarray(arr.astype(np.uint8))
