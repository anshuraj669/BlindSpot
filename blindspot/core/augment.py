"""Generic image degradations that mimic real capture conditions.

Applied after the family renderer, driven by the common difficulty axes
(`degradation`, `rotation`). Parameters are kept conservative so that the
evidence needed to answer stays visible at every level.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

DEGRADATION = {
    "none": None,
    "low": {"blur": 0.5, "noise": 5.0, "jpeg": 75, "glare": 0.0, "jitter": 0.05},
    "high": {"blur": 0.9, "noise": 11.0, "jpeg": 45, "glare": 0.35, "jitter": 0.12},
}


def apply(img: Image.Image, difficulty: dict, rng: random.Random, bg=(255, 255, 255)) -> Image.Image:
    img = img.convert("RGB")
    params = DEGRADATION.get(difficulty.get("degradation", "none"))
    if params:
        img = _degrade(img, params, rng)
    angle = difficulty.get("rotation", 0) or 0
    if angle:
        sign = rng.choice([-1, 1])
        img = img.rotate(sign * angle, resample=Image.BICUBIC, expand=True, fillcolor=bg)
    return img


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
