"""Business charts: bar and line charts as they appear in reports and dashboards.

Application: AI assistants that read charts in financial filings, BI dashboards
and slide decks. Errors propagate straight into business decisions, and
truncated axes are a classic way charts mislead readers (human or AI).
"""

from __future__ import annotations

import random

from PIL import Image, ImageDraw

from blindspot.core.draw import color_dist, fmt_num, font
from blindspot.core.family import Family, register, coin
from blindspot.core.types import Check, Question, RenderResult

SS = 2
THEMES = [
    ("Quarterly revenue by region", "Revenue ($M)",
     ["North", "South", "East", "West", "Central", "Pacific", "Atlantic", "Mountain", "Gulf"]),
    ("Units sold by product line", "Units (thousands)",
     ["Alpha", "Bravo", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Harbor", "Iris"]),
    ("Defects found per plant", "Defects",
     ["Plant A", "Plant B", "Plant C", "Plant D", "Plant E", "Plant F", "Plant G", "Plant H", "Plant J"]),
    ("Support tickets by team", "Tickets",
     ["Billing", "Login", "Mobile", "Search", "Payments", "Reports", "Admin", "API", "Email"]),
]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
LINE_THEMES = [("Monthly active users", "Users (thousands)"), ("Average order value", "Order value ($)"),
               ("Energy use per month", "Energy (MWh)")]
GRID_STEPS = [5, 10, 20, 25, 50]
PALETTE = [(66, 133, 244), (219, 68, 55), (15, 157, 88), (142, 68, 173), (0, 137, 123), (230, 115, 0)]
BACKGROUNDS = [(255, 255, 255), (250, 250, 246), (246, 248, 252)]
INK = (40, 40, 44)
GRID = (218, 218, 222)


@register
class Charts(Family):
    name = "charts"
    version = "1"
    title = "Business charts"
    application = "AI assistants that read charts in financial reports, BI dashboards and slide decks."
    why_errors_matter = ("Misread values or rankings flow straight into business decisions; "
                         "truncated axes visually exaggerate differences and mislead careless readers.")
    axes = {
        "chart_type": ["bar", "line"],
        "n_items": [4, 6, 9],
        "annotations": ["labels", "none"],
        "axis": ["zero", "truncated"],
    }

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["n_items"])
        ctype = difficulty["chart_type"]
        if ctype == "line":
            title, ylab = rng.choice(LINE_THEMES)
            cats = MONTHS[:n]
        else:
            title, ylab, pool = rng.choice(THEMES)
            cats = sorted(rng.sample(pool, n), key=pool.index)
        for _ in range(1000):
            grid = rng.choice(GRID_STEPS)
            k = rng.randint(5, 8)
            if difficulty["axis"] == "truncated":
                y_min = grid * rng.randint(3, 8)
                lo = y_min + grid * 0.3
            else:
                y_min = 0
                lo = grid * 0.4
            y_max = y_min + grid * k
            values = [rng.randint(int(lo), int(y_max - grid * 0.15)) for _ in cats]
            s = sorted(values)
            if s[-1] - s[-2] < grid * 0.5 or s[1] - s[0] < grid * 0.5:
                continue  # need unambiguous highest and lowest
            thresholds = [t for t in range(y_min + grid, y_max, grid)
                          if all(abs(v - t) >= grid * 0.3 for v in values)
                          and 0 < sum(v > t for v in values) < n]
            if not thresholds:
                continue
            break
        else:
            raise RuntimeError("could not sample a valid chart")
        return {"chart_type": ctype, "title": title, "y_label": ylab, "categories": cats,
                "values": values, "y_min": y_min, "y_max": y_max, "grid_step": grid,
                "show_labels": difficulty["annotations"] == "labels",
                "truncated": difficulty["axis"] == "truncated", "thresholds": thresholds}

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        cats, vals, grid = scene["categories"], scene["values"], scene["grid_step"]
        item = "month" if scene["chart_type"] == "line" else "category"
        items = "months" if scene["chart_type"] == "line" else "categories"
        read_skill = "perception.ocr_label" if scene["show_labels"] else "perception.axis_interpolation"
        trunc = ["reasoning.misleading_axis"] if scene["truncated"] else []
        span = (scene["y_min"], scene["y_max"])
        qs = []

        i = rng.randrange(len(cats))
        qs.append(Question(
            qtype="read_value", text=f"In the chart '{scene['title']}', what is the value for {cats[i]}?",
            answer=vals[i], answer_type="number", tolerance=grid * 0.25, domain=span,
            skills=["perception.read_value", read_skill],
        ))

        order = sorted(range(len(cats)), key=lambda j: vals[j])
        qs.append(Question(
            qtype="argmax", text=f"Which {item} has the highest value?",
            answer=cats[order[-1]], answer_type="choice", choices=list(cats),
            margin=(vals[order[-1]] - vals[order[-2]]) / grid, min_margin=0.5,
            skills=["reasoning.comparison"],
        ))
        qs.append(Question(
            qtype="argmin", text=f"Which {item} has the lowest value?",
            answer=cats[order[0]], answer_type="choice", choices=list(cats),
            margin=(vals[order[1]] - vals[order[0]]) / grid, min_margin=0.5,
            skills=["reasoning.comparison"],
        ))

        a, b = rng.sample(range(len(cats)), 2)
        if vals[a] < vals[b]:
            a, b = b, a
        qs.append(Question(
            qtype="difference", text=f"By how much does the value for {cats[a]} exceed the value for {cats[b]}?",
            answer=vals[a] - vals[b], answer_type="number", tolerance=grid * 0.5,
            domain=(0, span[1] - span[0]), skills=["perception.read_value", "reasoning.arithmetic", read_skill],
        ))

        t = rng.choice(scene["thresholds"])
        qs.append(Question(
            qtype="count_above", text=f"How many {items} have a value greater than {fmt_num(t)}?",
            answer=sum(v > t for v in vals), answer_type="integer", domain=(0, len(cats)),
            margin=min(abs(v - t) for v in vals) / grid, min_margin=0.3,
            skills=["counting", "reasoning.threshold"],
        ))

        q = self._ratio_question(scene, rng, trunc)
        if q:
            qs.append(q)
        return qs

    def _ratio_question(self, scene, rng, trunc) -> Question | None:
        """'Is A more than twice B?' On truncated axes, prefer pairs where the
        bar heights suggest the opposite of the true answer."""
        cats, vals, y0 = scene["categories"], scene["values"], scene["y_min"]
        by_answer = {True: [], False: []}
        for a in range(len(cats)):
            for b in range(len(cats)):
                if a == b or vals[b] <= 0:
                    continue
                ratio = vals[a] / vals[b]
                if abs(ratio - 2) < 0.25:
                    continue
                visual = (vals[a] - y0) / max(vals[b] - y0, 1e-9)
                misleading = (visual > 2) != (ratio > 2)
                by_answer[ratio > 2].append((misleading, a, b, ratio))
        # Only ask when both answers are possible, so yes/no stays balanced
        # and the answer can't be guessed from the chart type alone.
        if not by_answer[True] or not by_answer[False]:
            return None
        pairs = by_answer[coin(rng, "ratio_twice")]
        if scene["truncated"] and any(p[0] for p in pairs):
            pairs = [p for p in pairs if p[0]]
        _, a, b, ratio = rng.choice(pairs)
        return Question(
            qtype="ratio_twice", text=f"Is the value for {cats[a]} more than twice the value for {cats[b]}?",
            answer=ratio > 2, answer_type="boolean", margin=abs(ratio - 2), min_margin=0.25,
            skills=["reasoning.proportion"] + trunc,
        )

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        n = len(scene["categories"])
        W, H = (1000 if n > 6 else 900), 600
        x0, x1, y0, y1 = 100, W - 40, 80, H - 80
        bg = style_rng.choice(BACKGROUNDS)
        color = style_rng.choice(PALETTE)
        S = SS
        img = Image.new("RGB", (W * S, H * S), bg)
        d = ImageDraw.Draw(img)
        lo, hi, grid = scene["y_min"], scene["y_max"], scene["grid_step"]

        def Y(v):
            return y1 - (v - lo) / (hi - lo) * (y1 - y0)

        tick_px, title_px = 15, 24
        d.text((W / 2 * S, 36 * S), scene["title"], font=font(title_px * S), fill=INK, anchor="mm")
        d.text((x0 * S, (y0 - 22) * S), scene["y_label"], font=font(tick_px * S), fill=INK, anchor="lm")
        for v in range(lo, hi + 1, grid):
            d.line([(x0 * S, Y(v) * S), (x1 * S, Y(v) * S)], fill=GRID, width=S)
            d.text(((x0 - 10) * S, Y(v) * S), fmt_num(v), font=font(tick_px * S), fill=INK, anchor="rm")
        d.line([(x0 * S, y0 * S), (x0 * S, y1 * S)], fill=INK, width=2 * S)
        d.line([(x0 * S, y1 * S), (x1 * S, y1 * S)], fill=INK, width=2 * S)

        slot = (x1 - x0) / n
        items = []
        pts = []
        for i, (c, v) in enumerate(zip(scene["categories"], scene["values"])):
            xc = x0 + slot * (i + 0.5)
            items.append({"x": xc, "value": v})
            d.text((xc * S, (y1 + 22) * S), c, font=font(tick_px * S), fill=INK, anchor="mm")
            if scene["chart_type"] == "bar":
                bw = slot * 0.6
                d.rectangle([(xc - bw / 2) * S, Y(v) * S, (xc + bw / 2) * S, (y1 - 1) * S], fill=color)
            pts.append((xc * S, Y(v) * S))
        if scene["chart_type"] == "line":
            d.line(pts, fill=color, width=3 * S, joint="curve")
            for (px_, py_) in pts:
                d.ellipse([px_ - 6 * S, py_ - 6 * S, px_ + 6 * S, py_ + 6 * S], fill=color)
        if scene["show_labels"]:
            for it in items:
                off = 16 if scene["chart_type"] == "bar" else 20
                d.text((it["x"] * S, (Y(it["value"]) - off) * S), fmt_num(it["value"]),
                       font=font(14 * S), fill=INK, anchor="mm")

        img = img.resize((W, H), Image.LANCZOS)
        meta = {"plot": [x0, y0, x1, y1], "y_min": lo, "y_max": hi, "items": items, "color": color,
                "chart_type": scene["chart_type"], "background": bg, "min_text_px": 14}
        return RenderResult(img, meta)

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Measure every bar top / line marker from the pixels and convert back
        through the axis scale; it must match the ground-truth value."""
        img = render.image.convert("RGB")
        px = img.load()
        m = render.meta
        x0, y0, x1, y1 = m["plot"]
        lo, hi = m["y_min"], m["y_max"]
        limit = scene["grid_step"] / 8
        worst = 0.0
        # compare with the ground truth in the scene, never with the renderer's own record of the values
        if len(m["items"]) != len(scene["values"]):
            return [Check("cv_values_match", False, f"{len(m['items'])} bars drawn, {len(scene['values'])} in the data")]
        for it, truth in zip(m["items"], scene["values"]):
            x = int(round(it["x"]))
            if m["chart_type"] == "bar":
                y = y1 - 3
                while y > y0 - 5 and color_dist(px[x, y], m["color"]) < 60:
                    y -= 1
                top = y + 0.5
            else:
                ys = [y for y in range(int(y0) - 10, int(y1) + 1) if color_dist(px[x, y], m["color"]) < 60]
                top = sum(ys) / len(ys) if ys else float("nan")
            est = lo + (y1 - top) / (y1 - y0) * (hi - lo)
            worst = max(worst, abs(est - truth))
        return [Check("cv_values_match", worst <= limit, f"max error {worst:.3g} <= {limit:.3g}")]
