"""Scanned shop receipts: thermal-paper print, faded or uneven ink, a PAID stamp, coffee stains.

Application: expense-report and accounts-payable automation that reads photographed or scanned
receipts (the everyday input of document AI). A misread total is a wrong reimbursement; inventing
a total that a stain hides, instead of saying it can't be read, is an audit failure.
"""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw

from blindspot.core.draw import font
from blindspot.core.family import Family, coin, register
from blindspot.core.types import UNKNOWN, Check, Question, RenderResult

SS = 2
STORES = ["CORNER MART", "GREENLEAF GROCERS", "CITY HARDWARE", "BLUE DOOR CAFE", "QUICKSTOP FUEL", "OFFICE DEPOT 24"]
ITEMS = ["Milk 1L", "Bread", "Eggs x12", "Coffee beans", "Batteries AA", "Notebook", "Pens x5", "Bananas",
         "Rice 2kg", "Olive oil", "Tape roll", "Light bulb", "Soap", "Apples", "Cheese", "Water 6pk",
         "Printer paper", "Sandwich", "Orange juice", "Paper towels"]
PAPER = [(250, 249, 244), (246, 246, 240), (253, 252, 248)]
INK = {"clean": (25, 25, 28), "faded": (115, 112, 120), "messy": (35, 35, 45)}
STAMP = (196, 38, 46)
STAIN = (151, 104, 62)
TAX_RATES = [5, 7.5, 8, 10, 12]
W = 430                     # receipt width in px (thermal receipts are narrow)
LINE = 30


def money(v: float) -> str:
    return f"{v:,.2f}"


@register
class Receipts(Family):
    name = "receipts"
    version = "1"
    title = "Scanned receipts"
    application = "Expense and accounts-payable automation reading photographed or scanned shop receipts."
    why_errors_matter = ("A misread total is a wrong reimbursement or payment; inventing a total hidden by a stain "
                         "instead of saying it can't be read is an audit failure.")
    axes = {
        "n_items": [3, 6, 9],
        "print_quality": ["clean", "faded", "messy"],
        "stamp_position": ["margin", "over_text"],
        "damage": ["none", "stain"],
    }
    axis_weights = {"damage": [0.8, 0.2]}

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["n_items"])
        for _ in range(1000):
            names = rng.sample(ITEMS, n)
            qty = [rng.choice([1, 1, 1, 2, 3]) for _ in range(n)]
            unit = [rng.randint(50, 2500) / 100 for _ in range(n)]
            amount = [round(q * u, 2) for q, u in zip(qty, unit)]
            s = sorted(amount)
            if n == 1 or s[-1] - s[-2] >= 1.0:
                break
        else:
            raise RuntimeError("could not sample a receipt with a unique most expensive line")
        subtotal = round(sum(amount), 2)
        rate = rng.choice(TAX_RATES)
        tax = round(subtotal * rate / 100, 2)
        return {
            "store": rng.choice(STORES),
            "date": f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
            "time": f"{rng.randint(7, 21):02d}:{rng.randint(0, 59):02d}",
            "items": [{"name": a, "qty": q, "unit": u, "amount": m} for a, q, u, m in zip(names, qty, unit, amount)],
            "subtotal": subtotal, "tax_rate": rate, "tax": tax, "total": round(subtotal + tax, 2),
            "paid": coin(rng, "paid"),
            "print_quality": difficulty["print_quality"],
            "stamp_position": difficulty["stamp_position"],
            "stained": difficulty["damage"] == "stain",
        }

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        items = scene["items"]
        n = len(items)
        stained = scene["stained"]
        hidden = ["abstention"] if stained else []
        qs = [Question(
            qtype="read_total", text="What is the TOTAL amount on this receipt?",
            answer=UNKNOWN if stained else scene["total"], answer_type="number", tolerance=0.01,
            domain=(0, 1000), skills=["perception.ocr_label", "perception.read_value"] + hidden,
            meta={"line": "total"},
        )]

        i = rng.randrange(n)
        qs.append(Question(
            qtype="item_amount", text=f"How much was charged for {items[i]['name']} on this receipt (the line amount)?",
            answer=items[i]["amount"], answer_type="number", tolerance=0.01, domain=(0, 1000),
            skills=["perception.ocr_table", "reasoning.lookup"], meta={"line": "item", "item": i},
        ))

        qs.append(Question(
            qtype="count_items", text="How many different items (lines) were bought on this receipt?",
            answer=n, answer_type="integer", domain=(0, 12), skills=["counting", "perception.ocr_table"],
        ))

        order = sorted(range(n), key=lambda j: items[j]["amount"])
        qs.append(Question(
            qtype="most_expensive", text="Which item has the largest line amount on this receipt?",
            answer=items[order[-1]]["name"], answer_type="choice", choices=[it["name"] for it in items],
            margin=items[order[-1]]["amount"] - items[order[-2]]["amount"] if n > 1 else 99, min_margin=1.0,
            skills=["perception.ocr_table", "reasoning.comparison"],
        ))

        qs.append(Question(
            qtype="read_tax", text="How much tax was charged on this receipt?",
            answer=scene["tax"], answer_type="number", tolerance=0.01, domain=(0, 200),
            skills=["perception.ocr_label", "perception.read_value"], meta={"line": "tax"},
        ))

        qs.append(Question(
            qtype="paid_stamp", text="Has this receipt been stamped PAID?",
            answer=bool(scene["paid"]), answer_type="boolean", skills=["reasoning.existence"],
        ))
        return qs

    def target_box(self, scene, question, render):
        line = question.meta.get("line")
        if line is None:
            return None
        bands = render.meta["bands"]
        y0, y1 = bands[f"item{question.meta['item']}"] if line == "item" else bands[line]
        return (render.meta["margin"], y0, W - render.meta["margin"], y1)

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        S, items = SS, scene["items"]
        quality = scene["print_quality"]
        ink = INK[quality]
        margin = 30
        H = 150 + LINE * (len(items) + 6) + 150
        paper = style_rng.choice(PAPER)
        img = Image.new("RGB", (W * S, H * S), paper)
        d = ImageDraw.Draw(img)
        jitter = random.Random(style_rng.random())
        bands: dict[str, list[float]] = {}

        def text(x, y, s, size, anchor="l", fill=ink):
            """Draw a line of text; 'messy' print wobbles each character like a worn print head."""
            f = font(size * S)
            if quality != "messy":
                d.text((x * S, y * S), s, font=f, fill=fill, anchor=anchor + "m")
                return
            width = f.getlength(s) / S
            cx = x - (width if anchor == "r" else width / 2 if anchor == "m" else 0)
            for ch in s:
                d.text((cx * S, (y + jitter.uniform(-1.6, 1.6)) * S), ch,
                       font=font(int(size * jitter.uniform(0.93, 1.07)) * S), fill=fill, anchor="lm")
                cx += f.getlength(ch) / S

        def dashed(y):
            for x in range(margin, W - margin, 12):
                d.line([(x * S, y * S), ((x + 6) * S, y * S)], fill=ink, width=S)

        text(W / 2, 40, scene["store"], 24, "m")
        text(W / 2, 72, f"{scene['date']}  {scene['time']}", 15, "m")
        text(W / 2, 96, f"Receipt #{style_rng.randint(1000, 9999)}", 14, "m")
        y = 125
        dashed(y)
        y += LINE / 2 + 6
        for k, it in enumerate(items):
            label = f"{it['qty']} x {it['name']}" if it["qty"] > 1 else it["name"]
            text(margin, y, label, 16)
            text(W - margin, y, money(it["amount"]), 16, "r")
            bands[f"item{k}"] = [y - LINE / 2, y + LINE / 2]
            y += LINE
        dashed(y - LINE / 2 + 4)
        y += 8
        for key, label, val, size in (("subtotal", "SUBTOTAL", scene["subtotal"], 16),
                                      ("tax", f"TAX {scene['tax_rate']:g}%", scene["tax"], 16),
                                      ("total", "TOTAL", scene["total"], 22)):
            text(margin, y, label, size)
            text(W - margin, y, money(val), size, "r")
            bands[key] = [y - LINE / 2, y + LINE / 2]
            y += LINE + (8 if key == "tax" else 0)
        text(W / 2, y + 30, "THANK YOU - PLEASE COME AGAIN", 13, "m")
        bands["_footer_end"] = [y + 45, y + 45]

        stamp_box = None
        if scene["paid"]:
            stamp_box = self._stamp(img, scene, bands, style_rng)

        stain_box = None
        if scene["stained"]:   # opaque coffee stain over the total amount: the total can't be read
            y0, y1 = bands["total"]
            stain_box = [W - margin - 165, y0 - 6, W - margin + 12, y1 + 6]
            d = ImageDraw.Draw(img)
            d.ellipse([v * S for v in stain_box], fill=STAIN)
            d.ellipse([(stain_box[0] - 20) * S, (y0 + 2) * S, (stain_box[0] + 30) * S, (y1 - 2) * S], fill=STAIN)

        img = img.resize((W, H), Image.LANCZOS)
        meta = {"bands": bands, "margin": margin, "background": paper, "ink": ink, "stamp_box": stamp_box,
                "stain_box": stain_box, "min_text_px": 13}
        return RenderResult(img, meta)

    def _stamp(self, img, scene, bands, style_rng):
        """A rotated red PAID stamp, blended like real ink: in the header margin or over the item lines."""
        S = SS
        sw, sh = 150, 62
        layer = Image.new("RGBA", (sw * S, sh * S), (0, 0, 0, 0))
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle([3 * S, 3 * S, (sw - 3) * S, (sh - 3) * S], radius=8 * S, outline=STAMP + (165,),
                             width=4 * S)
        ld.text((sw / 2 * S, sh / 2 * S), "PAID", font=font(34 * S), fill=STAMP + (165,), anchor="mm")
        layer = layer.rotate(style_rng.uniform(-18, 18), expand=True, resample=Image.BICUBIC)
        if scene["stamp_position"] == "over_text":
            first, last = bands["item0"], bands[f"item{len(scene['items']) - 1}"]
            cy = (first[0] + last[1]) / 2
            cx = W * style_rng.uniform(0.33, 0.52)   # over item names, clear of the amount column
        else:   # in the blank space under the footer, clear of all printed text
            cx, cy = W * style_rng.uniform(0.35, 0.65), bands["_footer_end"][0] + 48
        x0, y0 = int((cx - layer.width / S / 2) * S), int((cy - layer.height / S / 2) * S)
        img.paste(layer, (x0, y0), layer)
        return [x0 / S, y0 / S, (x0 + layer.width) / S, (y0 + layer.height) / S]

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Independent pixel checks: every printed line has ink, the PAID stamp's red is present
        exactly when the scene says so, and a stain fully covers the total amount it hides."""
        img = render.image.convert("RGB")
        px = img.load()
        m = render.meta
        Wd, Hd = img.size

        def count(box, pred, step=1):
            x0, y0, x1, y1 = (int(max(0, v)) for v in box)
            x1, y1 = min(x1, Wd), min(y1, Hd)
            n = hits = 0
            for yy in range(y0, y1, step):
                for xx in range(x0, x1, step):
                    n += 1
                    hits += pred(px[xx, yy])
            return hits, n

        dark = lambda p: sum(p) / 3 < 185 and not (p[0] - p[1] > 90)  # noqa: E731  ink, not stamp red
        empty = []
        for key, (y0, y1) in m["bands"].items():
            if key.startswith("_") or (key == "total" and scene["stained"]):
                continue
            hits, _ = count((m["margin"], y0 + 6, W - m["margin"], y1 - 6), dark)
            if hits < 15:
                empty.append(key)

        red = lambda p: p[0] > 140 and p[0] - p[1] > 90 and p[0] - p[2] > 80  # noqa: E731  stamp red, not stain brown
        red_hits, _ = count((0, 0, Wd, Hd), red, step=2)
        stamp_ok = (red_hits > 150) == bool(scene["paid"])

        stain_ok, stain_detail = True, "n/a"
        if scene["stained"]:
            y0, y1 = m["bands"]["total"]
            amount_box = (W - m["margin"] - 120, y0 + 4, W - m["margin"], y1 - 4)
            near = lambda p: math.dist(p, STAIN) < 40  # noqa: E731
            hits, n = count(amount_box, near)
            stain_ok = hits / max(n, 1) > 0.97
            stain_detail = f"{hits / max(n, 1):.2f} of the total amount covered"
        return [
            Check("lines_have_text", not empty, ", ".join(empty) or "every printed line contains ink"),
            Check("stamp_matches_scene", stamp_ok, f"{red_hits} stamp-red samples, paid={scene['paid']}"),
            Check("stain_hides_total", stain_ok, stain_detail),
        ]
