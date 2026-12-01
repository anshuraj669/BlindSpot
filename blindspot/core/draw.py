"""Small drawing helpers shared by renderers."""

from __future__ import annotations

from functools import lru_cache

from PIL import ImageDraw, ImageFont


@lru_cache(maxsize=64)
def font(size: int) -> ImageFont.FreeTypeFont:
    # Pillow's bundled font: identical on every machine, so renders are reproducible.
    return ImageFont.load_default(size=max(6, int(size)))


def text_center(draw: ImageDraw.ImageDraw, xy, text: str, size: int, fill) -> None:
    draw.text(xy, text, font=font(size), fill=fill, anchor="mm")


def fmt_num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def color_dist(a, b) -> float:
    return sum((int(x) - int(y)) ** 2 for x, y in zip(a[:3], b[:3])) ** 0.5
