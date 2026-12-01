"""Retail shelves: products in slots on store shelves, with a product legend.

Application: shelf-monitoring cameras and store robots that audit stock levels,
find empty facings (out-of-stocks) and check planogram compliance. Miscounts
mean missed restocks and lost sales; claiming to count products hidden behind
a promo sign hides a blind spot from the store.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from blindspot.core.draw import color_dist, font
from blindspot.core.family import Family, register, coin
from blindspot.core.types import UNKNOWN, Check, Question, RenderResult

SS = 2
# name, colour, shape, width and height as a fraction of the slot
PRODUCTS = [
    ("cola", (200, 30, 40), "can", 0.50, 0.70),
    ("water", (40, 110, 215), "bottle", 0.32, 0.92),
    ("cereal", (240, 150, 20), "box", 0.74, 0.88),
    ("soup", (30, 150, 70), "jar", 0.64, 0.56),
    ("tea", (130, 60, 175), "carton", 0.62, 0.46),
]
COLOR = {p[0]: p[1] for p in PRODUCTS}
WALL = [(236, 233, 226), (226, 230, 234), (240, 240, 240)]
BOARD = [(140, 110, 80), (120, 124, 130)]
SIGN = (255, 182, 210)
INK = (30, 30, 34)
SLOT_W, ROW_H, LEFT, TOP = 70, 130, 110, 100
EMPTY_P = 0.2


def shelf_name(k: int) -> str:
    return f"shelf {k + 1}"


@register
class Shelves(Family):
    name = "shelves"
    version = "1"
    title = "Retail shelf audit"
    application = "Shelf-monitoring cameras and store robots counting stock, empty facings and product placement."
    why_errors_matter = ("Miscounted stock or missed empty slots mean missed restocks and lost sales; "
                         "guessing what is behind a promo sign hides a blind spot.")
    axes = {
        "n_shelves": [2, 3, 4],
        "slots": [6, 9, 12],
        "n_products": [3, 5],
        "occlusion": ["none", "one"],
    }
    axis_weights = {"occlusion": [0.8, 0.2]}

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n_sh, n_sl = int(difficulty["n_shelves"]), int(difficulty["slots"])
        products = [p[0] for p in rng.sample(PRODUCTS, int(difficulty["n_products"]))]
        shelves = []
        for _ in range(n_sh):
            # Shelves are usually stocked in blocks of one product, with gaps.
            row, k = [], 0
            while k < n_sl:
                p = rng.choice(products)
                for _ in range(min(rng.randint(1, 3), n_sl - k)):
                    row.append(None if rng.random() < EMPTY_P else p)
                    k += 1
            shelves.append(row)
        cover = None
        if difficulty["occlusion"] == "one":
            s = rng.randrange(n_sh)
            w = rng.randint(2, 3)
            a = rng.randrange(n_sl - w + 1)
            cover = {"shelf": s, "slots": list(range(a, a + w))}
        return {"products": sorted(products), "shelves": shelves, "cover": cover}

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        sh, prods, cover = scene["shelves"], scene["products"], scene["cover"]
        n_sh, n_sl = len(sh), len(sh[0])
        occ = cover["shelf"] if cover else None
        hid = ["abstention"]
        qs: list[Question] = []

        def pick_shelf(p_occ=0.5):
            if occ is not None and rng.random() < p_occ:
                return occ
            return rng.choice([k for k in range(n_sh) if k != occ])

        k, p = pick_shelf(), rng.choice(prods)
        qs.append(Question(
            qtype="count_product_shelf", text=f"How many {p} items are on {shelf_name(k)} (shelves are numbered from the top)?",
            answer=UNKNOWN if k == occ else sum(x == p for x in sh[k]), answer_type="integer", domain=(0, n_sl),
            skills=["counting", "perception.legend_matching"] + (hid if k == occ else []),
        ))

        k = pick_shelf(0.3)
        qs.append(Question(
            qtype="count_empty_shelf", text=f"How many empty slots are there on {shelf_name(k)}?",
            answer=UNKNOWN if k == occ else sum(x is None for x in sh[k]), answer_type="integer", domain=(0, n_sl),
            skills=["counting", "perception.empty_space"] + (hid if k == occ else []),
        ))

        p = rng.choice(prods)
        qs.append(Question(
            qtype="count_product_total", text=f"How many {p} items are there across all shelves?",
            answer=UNKNOWN if cover else sum(x == p for row in sh for x in row), answer_type="integer",
            domain=(0, n_sh * n_sl), skills=["counting", "perception.legend_matching", "perception.multi_object"]
            + (hid if cover else []),
        ))

        # Most common product on a shelf: only where there is a clear winner.
        cands = []
        for k in range(n_sh):
            counts = sorted(((sum(x == p for x in sh[k]), p) for p in prods), reverse=True)
            if counts[0][0] - counts[1][0] >= 1:
                cands.append((k, counts[0][1], counts[0][0] - counts[1][0]))
        if cands:
            k, best, margin = rng.choice(cands)
            # A hidden slot could change the winner, so the occluded shelf is unanswerable.
            qs.append(Question(
                qtype="most_common_product", text=f"Which product appears most often on {shelf_name(k)}?",
                answer=UNKNOWN if k == occ else best, answer_type="choice", choices=list(prods),
                margin=margin, min_margin=1, skills=["counting", "reasoning.comparison"] + (hid if k == occ else []),
            ))

        want = coin(rng, "product_present")
        pairs = [(k, p) for k in range(n_sh) if k != occ for p in prods if (p in sh[k]) == want]
        if not pairs:
            want = not want
            pairs = [(k, p) for k in range(n_sh) if k != occ for p in prods if (p in sh[k]) == want]
        if pairs:
            k, p = rng.choice(pairs)
            qs.append(Question(
                qtype="product_present", text=f"Is there at least one {p} item on {shelf_name(k)}?",
                answer=want, answer_type="boolean", skills=["perception.legend_matching", "reasoning.existence"],
            ))

        empties = sorted(((sum(x is None for x in row), k) for k, row in enumerate(sh)), reverse=True)
        if n_sh >= 2 and empties[0][0] - empties[1][0] >= 1:
            qs.append(Question(
                qtype="most_empty_shelf", text="Which shelf has the most empty slots?",
                answer=UNKNOWN if cover else shelf_name(empties[0][1]), answer_type="choice",
                choices=[shelf_name(k) for k in range(n_sh)], margin=empties[0][0] - empties[1][0], min_margin=1,
                skills=["counting", "reasoning.comparison", "perception.empty_space"] + (hid if cover else []),
            ))
        return qs

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        S = SS
        sh = scene["shelves"]
        n_sh, n_sl = len(sh), len(sh[0])
        legend_w = 125 + sum(70 + len(p) * 10 for p in scene["products"]) + 30
        W = max(LEFT + n_sl * SLOT_W + 30, legend_w)
        H = TOP + n_sh * ROW_H + 30
        wall, board = style_rng.choice(WALL), style_rng.choice(BOARD)
        img = Image.new("RGB", (W * S, H * S), wall)
        d = ImageDraw.Draw(img)

        # legend
        x = 30
        d.text((x * S, 30 * S), "Products:", font=font(16 * S), fill=INK, anchor="lm")
        x += 95
        for p in scene["products"]:
            self._draw_product(d, p, x + 14, 52, 40, 44)
            d.text(((x + 34) * S, 30 * S), p, font=font(16 * S), fill=INK, anchor="lm")
            x += 40 + len(p) * 10 + 30

        slots = []
        for k, row in enumerate(sh):
            y_board = TOP + (k + 1) * ROW_H - 12
            d.rectangle([20 * S, y_board * S, (W - 20) * S, (y_board + 12) * S], fill=board)
            d.text((30 * S, (y_board - ROW_H / 2 + 6) * S), f"SHELF {k + 1}", font=font(15 * S), fill=INK, anchor="lm")
            for j, p in enumerate(row):
                x0 = LEFT + j * SLOT_W
                rect = [x0 + 3, y_board - ROW_H + 22, x0 + SLOT_W - 3, y_board]
                slots.append({"shelf": k, "slot": j, "rect": rect})
                if p is not None:
                    jit = style_rng.uniform(-2, 2)
                    self._draw_product(d, p, x0 + SLOT_W / 2 + jit, y_board, SLOT_W - 6, ROW_H - 22)
        cover = scene["cover"]
        if cover:
            y_board = TOP + (cover["shelf"] + 1) * ROW_H - 12
            a = LEFT + cover["slots"][0] * SLOT_W
            b = LEFT + (cover["slots"][-1] + 1) * SLOT_W
            d.rectangle([a * S, (y_board - ROW_H + 16) * S, b * S, y_board * S], fill=SIGN, outline=INK, width=2 * S)
            d.text(((a + b) / 2 * S, (y_board - ROW_H / 2 + 8) * S), "SALE", font=font(22 * S), fill=INK, anchor="mm")

        img = img.resize((W, H), Image.LANCZOS)
        return RenderResult(img, {"slots": slots, "background": wall, "min_text_px": 15})

    def _draw_product(self, d, name, cx, bottom, slot_w, slot_h):
        S = SS
        _, col, shape, fw, fh = next(p for p in PRODUCTS if p[0] == name)
        w, h = slot_w * fw, slot_h * fh
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, bottom - h, bottom
        light = tuple(min(255, c + 50) for c in col)
        if shape == "can":
            d.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=w * 0.25 * S, fill=col)
            d.rectangle([x0 * S, (y0 + h * 0.4) * S, x1 * S, (y0 + h * 0.5) * S], fill=light)
        elif shape == "bottle":
            d.rounded_rectangle([x0 * S, (y0 + h * 0.15) * S, x1 * S, y1 * S], radius=w * 0.3 * S, fill=col)
            d.rectangle([(cx - w * 0.22) * S, y0 * S, (cx + w * 0.22) * S, (y0 + h * 0.17) * S], fill=col)
        elif shape == "box":
            d.rectangle([x0 * S, y0 * S, x1 * S, y1 * S], fill=col)
            d.rectangle([(x0 + w * 0.15) * S, (y0 + h * 0.15) * S, (x1 - w * 0.15) * S, (y0 + h * 0.3) * S], fill=light)
        elif shape == "jar":
            d.ellipse([x0 * S, y0 * S, x1 * S, y1 * S], fill=col)
        else:  # carton
            d.polygon([(x0 * S, y1 * S), (x0 * S, (y0 + h * 0.25) * S), (cx * S, y0 * S),
                       (x1 * S, (y0 + h * 0.25) * S), (x1 * S, y1 * S)], fill=col)

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Classify every slot from its pixels (dominant product colour, or empty)
        and compare with the planogram in the scene data; hidden slots must be
        fully covered by the sign."""
        img = render.image.convert("RGB")
        px = img.load()
        cover = scene["cover"]
        hidden = {(cover["shelf"], j) for j in cover["slots"]} if cover else set()
        wrong, leaks = [], []
        for s in render.meta["slots"]:
            x0, y0, x1, y1 = s["rect"]
            counts = {p: 0 for p in COLOR}
            n = sign = 0
            for y in range(int(y0) + 2, int(y1) - 2, 2):
                for x in range(int(x0) + 2, int(x1) - 2, 2):
                    c = px[x, y]
                    n += 1
                    sign += color_dist(c, SIGN) < 40
                    for p, pc in COLOR.items():
                        counts[p] += color_dist(c, pc) < 60
            key = (s["shelf"], s["slot"])
            if key in hidden:
                if sign / n < 0.85:
                    leaks.append(f"{key}:{sign / n:.2f}")
                continue
            best = max(counts, key=counts.get)
            seen = best if counts[best] / n > 0.08 else None
            truth = scene["shelves"][s["shelf"]][s["slot"]]
            if seen != truth:
                wrong.append(f"{key}: saw {seen}, truth {truth}")
        return [Check("cv_slots_match", not wrong, "; ".join(wrong[:5]) or "every slot classified correctly"),
                Check("sign_hides_slots", not leaks, ", ".join(leaks) or ("n/a" if not cover else "covered"))]
