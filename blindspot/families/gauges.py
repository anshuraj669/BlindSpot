"""Industrial instrument panels: analog gauges with needles, red zones and nameplates.

Application: automated plant inspection (robots / CCTV reading legacy analog
instruments). A misread gauge means a missed over-pressure or over-temperature
alarm, so errors have direct safety and cost impact.
"""

from __future__ import annotations

import math
import random

from PIL import Image, ImageDraw

from blindspot.core.draw import color_dist, fmt_num, font, text_center
from blindspot.core.family import Family, register
from blindspot.core.types import UNKNOWN, Check, Question, RenderResult

SS = 2  # supersampling factor for anti-aliased drawing
CELL = 500

LABEL_UNITS = {
    "PRESSURE": ["psi", "bar", "kPa"],
    "OIL PRESS": ["psi", "bar"],
    "TEMP": ["°C", "°F"],
    "COOLANT": ["°C"],
    "FLOW": ["L/min", "gpm"],
    "LEVEL": ["%"],
    "VOLTAGE": ["V"],
    "SPEED": ["rpm x100"],
}
RANGES = {
    "simple": [(0, 100, 10), (0, 160, 20), (0, 200, 20), (0, 60, 10), (0, 10, 1), (0, 300, 50)],
    "unusual": [(-20, 120, 20), (-40, 60, 20), (0, 16, 2), (0, 250, 25), (50, 250, 25), (0, 4, 0.5)],
}
MINOR_DIV = {"low": [2], "medium": [4, 5], "high": [10]}

# unit conversions: (from_unit, to_unit, slope, intercept)
CONVERSIONS = {
    "psi": ("bar", 0.0689476, 0.0),
    "bar": ("psi", 14.5038, 0.0),
    "kPa": ("psi", 0.145038, 0.0),
    "°C": ("°F", 1.8, 32.0),
    "°F": ("°C", 1 / 1.8, -32.0 / 1.8),
}

PANEL_BG = [(52, 58, 64), (70, 80, 92), (200, 200, 194), (224, 222, 214)]
FACE = [(250, 250, 245), (255, 255, 255), (244, 239, 224)]
BEZEL = [(35, 35, 38), (150, 152, 158), (96, 74, 52)]
NEEDLE = [(200, 28, 28), (20, 20, 24), (225, 95, 0)]
INK = (30, 30, 34)
RED_ZONE = (215, 40, 40)

SWEEP_START = {270: 225.0, 180: 180.0}


def _snap(x: float, step: float) -> float:
    return round(round(x / step) * step, 10)


@register
class Gauges(Family):
    name = "gauges"
    version = "1"
    title = "Industrial instrument panels"
    application = "Automated inspection of analog gauges by robots and CCTV in plants, refineries and utilities."
    why_errors_matter = ("A misread pressure or temperature gauge means a missed alarm or a false shutdown; "
                         "an AI that guesses instead of saying 'cannot read' hides failures.")
    axes = {
        "n_gauges": [1, 2, 4],
        "tick_density": ["low", "medium", "high"],
        "scale": ["simple", "unusual"],
        "sweep": [270, 180],
        "occlusion": ["none", "one"],
    }
    axis_weights = {"occlusion": [0.8, 0.2]}

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["n_gauges"])
        sweep = int(difficulty["sweep"])
        labels = rng.sample(list(LABEL_UNITS), n)
        for _ in range(500):
            gauges = [self._sample_gauge(rng, lab, difficulty) for lab in labels]
            if n == 1:
                break
            fr = sorted((_frac(g) for g in gauges), reverse=True)
            if fr[0] - fr[1] >= 0.08:  # comparison question must have a clear winner
                break
        else:
            raise RuntimeError("could not sample a well-separated panel")
        if difficulty["occlusion"] == "one":
            gauges[rng.randrange(n)]["occluded"] = True
        return {"sweep": sweep, "gauges": gauges}

    def _sample_gauge(self, rng: random.Random, label: str, difficulty: dict) -> dict:
        lo, hi, major = rng.choice(RANGES[difficulty["scale"]])
        if label == "LEVEL":
            lo, hi, major = 0, 100, rng.choice([10, 20])
        div = rng.choice(MINOR_DIV[difficulty["tick_density"]])
        minor = major / div
        span = hi - lo
        redline = lo + _snap(rng.uniform(0.70, 0.88) * span, minor)
        in_red = rng.random() < 0.35
        res = minor / 10
        if in_red:
            a, b = redline + minor, hi - minor / 2
        else:
            a, b = lo + minor / 2, redline - minor
        value = _snap(rng.uniform(a, b), res)
        return {
            "label": label, "unit": rng.choice(LABEL_UNITS[label]),
            "min": lo, "max": hi, "major_step": major, "minor_div": div,
            "minor_step": round(minor, 10), "redline": round(redline, 10),
            "value": round(value, 10), "in_red": value >= redline, "occluded": False,
        }

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        gs = scene["gauges"]
        qs: list[Question] = []
        occluded = [g for g in gs if g["occluded"]]
        visible = [g for g in gs if not g["occluded"]]

        def pick(prefer_occluded=0.5):
            if occluded and (not visible or rng.random() < prefer_occluded):
                return rng.choice(occluded)
            return rng.choice(visible)

        g = pick()
        tol = g["minor_step"] / 2
        qs.append(Question(
            qtype="read_value",
            text=f"What is the current reading on the {g['label']} gauge, in {g['unit']}?",
            answer=UNKNOWN if g["occluded"] else g["value"], answer_type="number",
            tolerance=tol, domain=(g["min"], g["max"]),
            skills=["perception.read_value"] + (["abstention"] if g["occluded"] else []),
            meta={"gauge": g["label"]},
        ))

        g = pick(0.3)
        margin = abs(g["value"] - g["redline"]) / g["minor_step"]
        qs.append(Question(
            qtype="in_red_zone",
            text=f"Is the needle of the {g['label']} gauge inside the red zone?",
            answer=UNKNOWN if g["occluded"] else bool(g["in_red"]), answer_type="boolean",
            margin=margin, min_margin=1.0,
            skills=["reasoning.zone"] + (["abstention"] if g["occluded"] else []),
            meta={"gauge": g["label"]},
        ))

        g = pick(0.3)
        qs.append(Question(
            qtype="headroom",
            text=(f"How many {g['unit']} below the maximum value on its scale is the "
                  f"{g['label']} gauge currently reading?"),
            answer=UNKNOWN if g["occluded"] else round(g["max"] - g["value"], 6), answer_type="number",
            tolerance=g["minor_step"] / 2, domain=(0, g["max"] - g["min"]),
            skills=["perception.read_value", "reasoning.arithmetic"] + (["abstention"] if g["occluded"] else []),
            meta={"gauge": g["label"]},
        ))

        convertible = [x for x in gs if x["unit"] in CONVERSIONS]
        if convertible:
            g = rng.choice(convertible)
            to_unit, slope, icpt = CONVERSIONS[g["unit"]]
            ends = sorted([g["min"] * slope + icpt, g["max"] * slope + icpt])
            qs.append(Question(
                qtype="unit_conversion",
                text=(f"Convert the current reading of the {g['label']} gauge to {to_unit}. "
                      f"Round to one decimal place."),
                answer=UNKNOWN if g["occluded"] else round(g["value"] * slope + icpt, 4),
                answer_type="number",
                tolerance=round(g["minor_step"] / 2 * abs(slope) + 0.05, 6), domain=tuple(ends),
                skills=["perception.read_value", "reasoning.unit_conversion"]
                + (["abstention"] if g["occluded"] else []),
                meta={"gauge": g["label"]},
            ))

        if len(gs) >= 2:
            fr = sorted(((_frac(x), x["label"]) for x in gs), reverse=True)
            qs.append(Question(
                qtype="compare_fullness",
                text=("Which gauge's needle is closest to the top of its own scale "
                      "(the highest percentage of its full range)?"),
                answer=UNKNOWN if occluded else fr[0][1], answer_type="choice",
                choices=sorted(x["label"] for x in gs),
                margin=(fr[0][0] - fr[1][0]) * 100, min_margin=8.0,
                skills=["reasoning.comparison", "perception.multi_object"] + (["abstention"] if occluded else []),
            ))
            margin = min(abs(x["value"] - x["redline"]) / x["minor_step"] for x in gs)
            qs.append(Question(
                qtype="count_in_red",
                text="How many gauges on this panel have their needle inside the red zone?",
                answer=UNKNOWN if occluded else sum(1 for x in gs if x["in_red"]), answer_type="integer",
                domain=(0, len(gs)), margin=margin, min_margin=1.0,
                skills=["counting", "reasoning.zone", "perception.multi_object"]
                + (["abstention"] if occluded else []),
            ))
        return qs

    def target_box(self, scene, question, render):
        label = question.meta.get("gauge")
        if label is None:
            return None
        i = [g["label"] for g in scene["gauges"]].index(label)
        m = render.meta["gauges"][i]
        (cx, cy), r = m["center"], m["radius"]
        return (cx - r * 1.1, cy - r * 1.1, cx + r * 1.1, cy + r + 52)   # dial plus its name plate

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        gs = scene["gauges"]
        n = len(gs)
        cols = 1 if n == 1 else 2
        rows = math.ceil(n / cols)
        W, H = CELL * cols, CELL * rows
        bg = style_rng.choice(PANEL_BG)
        face = style_rng.choice(FACE)
        bezel = style_rng.choice(BEZEL)
        needle = style_rng.choice(NEEDLE)
        dark_panel = sum(bg) < 400
        plate_ink = (235, 235, 235) if dark_panel else INK

        img = Image.new("RGB", (W * SS, H * SS), bg)
        d = ImageDraw.Draw(img)
        meta_g = []
        sweep = scene["sweep"]
        start = SWEEP_START[sweep]
        r = CELL * 0.38
        tick_font = round(r * 0.085)
        plate_font = 22

        for i, g in enumerate(gs):
            cx = (i % cols) * CELL + CELL / 2 + style_rng.uniform(-6, 6)
            cy = (i // cols) * CELL + CELL * 0.45 + style_rng.uniform(-6, 6)
            self._draw_gauge(d, g, cx, cy, r, start, sweep, face, bezel, needle, tick_font)
            text_center(d, (cx * SS, (cy + r + 38) * SS), f"{g['label']}  ({g['unit']})", plate_font * SS, plate_ink)
            meta_g.append({"center": [cx, cy], "radius": r, "occluded": g["occluded"],
                           "needle_angle": _angle(g, g["value"], start, sweep)})

        img = img.resize((W, H), Image.LANCZOS)
        meta = {"gauges": meta_g, "needle_color": needle, "face_color": face, "start": start,
                "sweep": sweep, "background": bg, "min_text_px": min(tick_font, plate_font)}
        return RenderResult(img, meta)

    def _draw_gauge(self, d, g, cx, cy, r, start, sweep, face, bezel, needle, tick_font):
        S = SS

        def P(rad, ang):
            a = math.radians(ang)
            return ((cx + rad * math.cos(a)) * S, (cy - rad * math.sin(a)) * S)

        def box(rad):
            return [(cx - rad) * S, (cy - rad) * S, (cx + rad) * S, (cy + rad) * S]

        d.ellipse(box(r * 1.08), fill=bezel)
        d.ellipse(box(r), fill=face)
        # red zone arc (PIL angles are clockwise from 3 o'clock)
        a0, a1 = -_angle(g, g["redline"], start, sweep), -_angle(g, g["max"], start, sweep)
        if a1 < a0:
            a1 += 360
        d.arc(box(r * 0.955), a0, a1, fill=RED_ZONE, width=int(r * 0.07 * S))
        # ticks and labels
        n_minor = round((g["max"] - g["min"]) / g["minor_step"])
        for j in range(n_minor + 1):
            v = g["min"] + j * g["minor_step"]
            ang = _angle(g, v, start, sweep)
            major = j % g["minor_div"] == 0
            r_in = r * (0.78 if major else 0.86)
            d.line([P(r_in, ang), P(r * 0.95, ang)], fill=INK, width=max(1, int(r * (0.014 if major else 0.006) * S)))
            if major:
                x, y = P(r * 0.66, ang)
                d.text((x, y), fmt_num(round(v, 6)), font=font(tick_font * S), fill=INK, anchor="mm")
        if g["occluded"]:
            # opaque condensation / grime patch hiding the needle completely
            d.ellipse(box(r * 0.9), fill=(186, 190, 192))
            d.ellipse(box(r * 0.6), fill=(176, 180, 183))
            return
        ang = _angle(g, g["value"], start, sweep)
        tip = P(r * 0.84, ang)
        tail = P(r * 0.16, ang + 180)
        left, right = P(r * 0.028, ang + 90), P(r * 0.028, ang - 90)
        d.polygon([tip, left, tail, right], fill=needle)
        d.ellipse(box(r * 0.075), fill=needle)

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Independent check: read each needle back from the pixels with a simple
        computer-vision scan and compare with the ground-truth value."""
        img = render.image.convert("RGB")
        px = img.load()
        m = render.meta
        needle = m["needle_color"]
        checks = [Check("needle_contrast", color_dist(needle, m["face_color"]) > 120,
                        f"dist={color_dist(needle, m['face_color']):.0f}")]
        for g, gm in zip(scene["gauges"], m["gauges"]):
            cx, cy = gm["center"]
            r = gm["radius"]
            best = _scan_needle(px, cx, cy, r, m["start"], m["sweep"], needle)
            if g["occluded"]:
                checks.append(Check(f"{g['label']}:needle_hidden", best[1] < 0.3, f"max needle score {best[1]:.2f}"))
                continue
            est_angle, score = best
            frac = (m["start"] - est_angle) / m["sweep"]
            est_value = g["min"] + frac * (g["max"] - g["min"])
            err = abs(est_value - g["value"])
            limit = g["minor_step"] / 4
            checks.append(Check(f"{g['label']}:cv_reading_matches", score >= 0.8 and err <= limit,
                                f"cv={est_value:.4g} truth={g['value']:.4g} err={err:.3g} limit={limit:.3g} score={score:.2f}"))
        return checks


def _frac(g: dict) -> float:
    return (g["value"] - g["min"]) / (g["max"] - g["min"])


def _angle(g: dict, v: float, start: float, sweep: float) -> float:
    return start - (v - g["min"]) / (g["max"] - g["min"]) * sweep


def _scan_needle(px, cx, cy, r, start, sweep, needle, step=0.2):
    """Return (angle, score) of the ray whose pixels best match the needle colour."""
    radii = [r * (0.25 + 0.03 * k) for k in range(12)]
    scores = []
    n = int(sweep / step) + 1
    for k in range(n):
        ang = start - k * step
        a = math.radians(ang)
        hits = 0
        for rad in radii:
            # Drawing coords are continuous; pixel i covers [i, i+1), hence floor.
            p = px[math.floor(cx + rad * math.cos(a)), math.floor(cy - rad * math.sin(a))]
            hits += color_dist(p, needle) < 70
        scores.append((ang, hits / len(radii)))
    top = max(s for _, s in scores)
    if top == 0:
        return (start, 0.0)
    best = [a for a, s in scores if s >= top - 1e-9]
    return (sum(best) / len(best), top)
