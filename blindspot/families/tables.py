"""Business documents: invoices, purchase orders and quotations with line-item tables.

Application: document AI that extracts data from scanned invoices, purchase
orders and reports (accounts payable automation, procurement, audit). A misread
price or a wrong total becomes a wrong payment, and a model that invents a
value for a redacted cell instead of saying so is a compliance risk.
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from blindspot.core.draw import font
from blindspot.core.family import Family, register, coin
from blindspot.core.types import UNKNOWN, Check, Question, RenderResult

SS = 2
ITEMS = ["Steel bolts", "Hex nuts", "Washers", "Copper wire", "Cable ties", "Door hinges", "Wall brackets",
         "Silicone sealant", "Rubber gaskets", "Fuses", "Relays", "Ball valves", "Air filters", "Bearings",
         "Coil springs", "Hose clamps", "Drill bits", "Pipe fittings"]
DOCS = [("INVOICE", "INV"), ("PURCHASE ORDER", "PO"), ("QUOTATION", "QT")]
VENDORS = ["Acme Industrial Supply", "Northwind Components", "Bluestone Hardware Co.", "Meridian Parts Ltd."]
UNITS = ["pcs", "box", "m", "pack", "set"]
HEADER_FILL = [(38, 70, 120), (60, 60, 66), (20, 110, 100), (120, 50, 50)]
PAPER = [(255, 255, 255), (252, 251, 246), (248, 249, 252)]
ZEBRA = (238, 240, 244)
RULE = (170, 172, 178)
INK = (30, 30, 34)
REDACT = (18, 18, 18)
MAX_QTY = 48
MAX_PRICE = 1000.0


def money(v: float, symbol: str) -> str:
    return f"{symbol}{v:,.2f}"


@register
class Tables(Family):
    name = "tables"
    version = "1"
    title = "Invoices and purchase orders"
    application = "Document AI that extracts line items and totals from invoices, purchase orders and quotations."
    why_errors_matter = ("A misread price or total becomes a wrong payment; inventing a value for a redacted "
                         "cell instead of saying it is not visible is an audit and compliance failure.")
    axes = {
        "n_rows": [4, 7, 10],
        "layout": ["grid", "minimal"],
        "distractors": ["none", "extra_columns"],
        "redaction": ["none", "one"],
    }
    axis_weights = {"redaction": [0.8, 0.2]}

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["n_rows"])
        doc, prefix = rng.choice(DOCS)
        items = rng.sample(ITEMS, n)
        for _ in range(1000):
            qty = [rng.randint(1, MAX_QTY) for _ in range(n)]
            price = [rng.randint(8, 4000) * 0.25 for _ in range(n)]
            totals = [round(q * p, 2) for q, p in zip(qty, price)]
            s = sorted(totals)
            if s[-1] - s[-2] < 1.0:
                continue  # unique largest line total
            thresholds = [t for t in range(2, MAX_QTY) if t not in qty and 0 < sum(q > t for q in qty) < n]
            if thresholds:
                break
        else:
            raise RuntimeError("could not sample a valid table")
        redacted = rng.randrange(n) if difficulty["redaction"] == "one" else None
        rows = [{"item": it, "sku": f"SKU-{rng.randint(10000, 99999)}", "unit": rng.choice(UNITS),
                 "qty": q, "price": p, "total": t}
                for it, q, p, t in zip(items, qty, price, totals)]
        return {"doc_type": doc, "doc_number": f"{prefix}-{rng.randint(10000, 99999)}",
                "vendor": rng.choice(VENDORS), "rows": rows, "redacted_row": redacted,
                "layout": difficulty["layout"], "extra_columns": difficulty["distractors"] == "extra_columns",
                "qty_thresholds": thresholds}

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        rows, red = scene["rows"], scene["redacted_row"]
        n = len(rows)
        doc = scene["doc_type"].lower()
        names = [r["item"] for r in rows]
        hidden = ["abstention"]
        qs: list[Question] = []

        i = red if red is not None and rng.random() < 0.5 else rng.randrange(n)
        qs.append(Question(
            qtype="lookup_price", text=f"On this {doc}, what is the unit price of {rows[i]['item']}?",
            answer=UNKNOWN if i == red else rows[i]["price"], answer_type="number", tolerance=0.01,
            domain=(0, MAX_PRICE), skills=["perception.ocr_table", "reasoning.lookup"] + (hidden if i == red else []),
            meta={"row": i},
        ))

        i = rng.randrange(n)
        qs.append(Question(
            qtype="lookup_qty", text=f"What quantity of {rows[i]['item']} is listed on this {doc}?",
            answer=rows[i]["qty"], answer_type="integer", domain=(0, MAX_QTY),
            skills=["perception.ocr_table", "reasoning.lookup"], meta={"row": i},
        ))

        order = sorted(range(n), key=lambda j: rows[j]["total"])
        qs.append(Question(
            qtype="argmax_total", text="Which item has the largest line total?",
            answer=UNKNOWN if red is not None else names[order[-1]], answer_type="choice", choices=list(names),
            margin=rows[order[-1]]["total"] - rows[order[-2]]["total"], min_margin=1.0,
            skills=["perception.ocr_table", "reasoning.comparison"] + (hidden if red is not None else []),
        ))

        t = rng.choice(scene["qty_thresholds"])
        qs.append(Question(
            qtype="count_qty_above", text=f"How many line items have a quantity greater than {t}?",
            answer=sum(r["qty"] > t for r in rows), answer_type="integer", domain=(0, n),
            margin=min(abs(r["qty"] - t) for r in rows), min_margin=1,
            skills=["perception.ocr_table", "counting", "reasoning.threshold"],
        ))

        qs.append(Question(
            qtype="sum_totals", text=f"What is the sum of all the line totals on this {doc}?",
            answer=UNKNOWN if red is not None else round(sum(r["total"] for r in rows), 2),
            answer_type="number", tolerance=0.01, domain=(0, n * MAX_QTY * MAX_PRICE),
            skills=["perception.ocr_table", "reasoning.arithmetic"] + (hidden if red is not None else []),
        ))

        visible = [j for j in range(n) if j != red]
        a, b = rng.sample(visible, 2)
        if (rows[a]["total"] > rows[b]["total"]) != coin(rng, "compare_totals"):
            a, b = b, a  # balance yes / no
        qs.append(Question(
            qtype="compare_totals",
            text=f"Is the line total for {rows[a]['item']} greater than the line total for {rows[b]['item']}?",
            answer=rows[a]["total"] > rows[b]["total"], answer_type="boolean",
            margin=abs(rows[a]["total"] - rows[b]["total"]), min_margin=0.01,
            skills=["perception.ocr_table", "reasoning.comparison"],
        ))
        return qs

    def target_box(self, scene, question, render):
        row = question.meta.get("row")
        if row is None:
            return None
        y0, y1 = render.meta["row_bands"][row]
        edges = render.meta["col_edges"]
        return (edges[0], y0, edges[-1], y1)

    # --------------------------------------------------------------- render
    def _columns(self, scene: dict) -> list[tuple[str, str, int, str]]:
        """(key, header, width, align)"""
        if scene["extra_columns"]:
            return [("item", "Item", 250, "l"), ("sku", "SKU", 130, "l"), ("qty", "Qty", 80, "r"),
                    ("unit", "Unit", 80, "l"), ("price", "Unit price", 180, "r"), ("total", "Line total", 190, "r")]
        return [("item", "Item", 380, "l"), ("qty", "Qty", 120, "r"), ("price", "Unit price", 200, "r"),
                ("total", "Line total", 210, "r")]

    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        S = SS
        cols = self._columns(scene)
        rows = scene["rows"]
        row_h, body_px, x0, top = 40, 17, 45, 175
        W = x0 * 2 + sum(c[2] for c in cols)
        H = top + (len(rows) + 1) * row_h + 60
        paper = style_rng.choice(PAPER)
        head = style_rng.choice(HEADER_FILL)
        symbol = style_rng.choice(["$", ""])
        img = Image.new("RGB", (W * S, H * S), paper)
        d = ImageDraw.Draw(img)

        d.text((x0 * S, 40 * S), scene["doc_type"], font=font(32 * S), fill=head, anchor="lm")
        d.text((x0 * S, 82 * S), scene["vendor"], font=font(18 * S), fill=INK, anchor="lm")
        d.text(((W - x0) * S, 40 * S), f"No. {scene['doc_number']}", font=font(17 * S), fill=INK, anchor="rm")
        d.text(((W - x0) * S, 70 * S), f"Date: 2026-{style_rng.randint(1, 12):02d}-{style_rng.randint(1, 28):02d}",
               font=font(15 * S), fill=INK, anchor="rm")
        d.text((x0 * S, 125 * S), "Currency: USD" if symbol else "All amounts in USD",
               font=font(15 * S), fill=INK, anchor="lm")

        edges = [x0]
        for c in cols:
            edges.append(edges[-1] + c[2])
        x_end = edges[-1]
        d.rectangle([x0 * S, top * S, x_end * S, (top + row_h) * S], fill=head)
        for k, (key, title, w, al) in enumerate(cols):
            tx = edges[k] + 10 if al == "l" else edges[k + 1] - 10
            d.text((tx * S, (top + row_h / 2) * S), title, font=font(body_px * S), fill=(255, 255, 255),
                   anchor="lm" if al == "l" else "rm")

        cells = []
        for r, row in enumerate(rows):
            y = top + (r + 1) * row_h
            if scene["layout"] == "minimal" and r % 2 == 1:
                d.rectangle([x0 * S, y * S, x_end * S, (y + row_h) * S], fill=ZEBRA)
            for k, (key, _, w, al) in enumerate(cols):
                v = row[key]
                txt = money(v, symbol) if key in ("price", "total") else str(v)
                tx = edges[k] + 10 if al == "l" else edges[k + 1] - 10
                d.text((tx * S, (y + row_h / 2) * S), txt, font=font(body_px * S), fill=INK,
                       anchor="lm" if al == "l" else "rm")
            cells.append([y, y + row_h])
        y_end = top + (len(rows) + 1) * row_h
        if scene["layout"] == "grid":
            for r in range(len(rows) + 2):
                y = top + r * row_h
                d.line([(x0 * S, y * S), (x_end * S, y * S)], fill=RULE, width=S)
            for x in edges:
                d.line([(x * S, top * S), (x * S, y_end * S)], fill=RULE, width=S)
        else:
            d.line([(x0 * S, y_end * S), (x_end * S, y_end * S)], fill=RULE, width=2 * S)

        red = scene["redacted_row"]
        keys = [c[0] for c in cols]
        if red is not None:
            ry0, ry1 = cells[red]
            a, b = edges[keys.index("price")], edges[keys.index("total") + 1]
            d.rectangle([(a + 4) * S, (ry0 + 5) * S, (b - 4) * S, (ry1 - 5) * S], fill=REDACT)

        img = img.resize((W, H), Image.LANCZOS)
        meta = {"col_edges": edges, "col_keys": keys, "row_bands": cells, "background": paper,
                "min_text_px": 15}
        return RenderResult(img, meta)

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Pixel checks on the table layout: every visible cell contains text, no
        text crosses a column boundary (so a value can't be read into the wrong
        column), and the redacted cells are fully opaque."""
        img = render.image.convert("L")
        px = img.load()
        m = render.meta
        edges, keys, bands = m["col_edges"], m["col_keys"], m["row_bands"]
        red = scene["redacted_row"]
        hidden_cols = {keys.index("price"), keys.index("total")}

        def dark_frac(x0, y0, x1, y1, thr=110):
            n = hits = 0
            for y in range(int(y0), int(y1)):
                for x in range(int(x0), int(x1)):
                    n += 1
                    hits += px[x, y] < thr
            return hits / max(n, 1), hits

        empty, crossings, leaks = [], [], []
        for r, (y0, y1) in enumerate(bands):
            for k in range(len(keys)):
                frac, hits = dark_frac(edges[k] + 6, y0 + 8, edges[k + 1] - 6, y1 - 8)
                if r == red and k in hidden_cols:
                    if frac < 0.95:
                        leaks.append(f"row{r}/{keys[k]}={frac:.2f}")
                elif hits < 12:
                    empty.append(f"row{r}/{keys[k]}")
            for k in range(1, len(keys)):
                if r == red and k == keys.index("total"):
                    continue  # the redaction bar spans this boundary on purpose
                _, hits = dark_frac(edges[k] - 3, y0 + 4, edges[k] + 3, y1 - 4)
                if hits:
                    crossings.append(f"row{r}@{keys[k]}")
        return [
            Check("cells_have_text", not empty, ", ".join(empty) or "all visible cells contain text"),
            Check("text_inside_columns", not crossings, ", ".join(crossings) or "no ink on column boundaries"),
            Check("redaction_opaque", not leaks, ", ".join(leaks) or ("n/a" if red is None else "fully covered")),
        ]
