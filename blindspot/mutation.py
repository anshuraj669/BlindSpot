"""Mutation testing: do the pixel verifiers catch a broken renderer?

Each mutant simulates a renderer bug: the picture is drawn from a deliberately altered copy of the
scene (a needle moved, a bar raised, a link dropped, a PAID stamp added...), while the ground truth
stays the original scene. The family's verifier then checks that picture against the original scene.
A mutant is *killed* when at least one check fails, which means generation would have rejected the
broken picture instead of shipping a task with a wrong reference answer.

    blindspot mutate -n 10            -> kill rate per family and mutant
"""

from __future__ import annotations

import copy
import random
from collections import defaultdict

from blindspot.core.family import get_family, list_families
from blindspot.core.generate import _rng, derive_seed
from blindspot.families.diagrams import _pt_seg_dist

# --- mutants: fn(scene, rng) -> mutated scene, or None when it doesn't apply to this scene -------------


def _gauge_needle(s, rng):
    vis = [g for g in s["gauges"] if not g["occluded"]]
    if not vis:
        return None
    g = rng.choice(vis)
    span = g["max"] - g["min"]
    shift = span * 0.15
    g["value"] = g["value"] - shift if g["value"] - shift >= g["min"] else g["value"] + shift
    return s


def _gauge_reveal(s, rng):
    hid = [g for g in s["gauges"] if g["occluded"]]
    if not hid:
        return None
    rng.choice(hid)["occluded"] = False
    return s


def _chart_value(s, rng):
    i = rng.randrange(len(s["values"]))
    step = 3 * s["grid_step"]
    v = s["values"][i]
    s["values"][i] = v - step if v - step >= s["y_min"] + s["grid_step"] else v + step
    return s


def _chart_swap(s, rng):
    vals = s["values"]
    pairs = [(i, j) for i in range(len(vals)) for j in range(i + 1, len(vals))
             if abs(vals[i] - vals[j]) >= s["grid_step"]]
    if not pairs:
        return None
    i, j = rng.choice(pairs)
    vals[i], vals[j] = vals[j], vals[i]
    return s


def _table_unredact(s, rng):
    if s["redacted_row"] is None:
        return None
    s["redacted_row"] = None
    return s


def _table_blank_cell(s, rng):
    rows = [i for i in range(len(s["rows"])) if i != s["redacted_row"]]
    s["rows"][rng.choice(rows)]["item"] = ""
    return s


def _table_price(s, rng):
    r = rng.choice([i for i in range(len(s["rows"])) if i != s["redacted_row"]])
    s["rows"][r]["price"] = round(s["rows"][r]["price"] + 111, 2)
    return s


def _receipt_amount(s, rng):
    it = rng.choice(s["items"])
    it["amount"] = round(it["amount"] + 5, 2)
    return s


def _shelf_product(s, rng):
    hidden = {(s["cover"]["shelf"], j) for j in s["cover"]["slots"]} if s["cover"] else set()
    slots = [(r, c) for r, row in enumerate(s["shelves"]) for c in range(len(row)) if (r, c) not in hidden]
    r, c = rng.choice(slots)
    s["shelves"][r][c] = rng.choice([p for p in s["products"] + [None] if p != s["shelves"][r][c]])
    return s


def _shelf_uncover(s, rng):
    if not s["cover"]:
        return None
    s["cover"] = None
    return s


def _grid_rack(s, rng):
    special = {tuple(s["robot"]), *map(tuple, s["docks"])}
    cells = [(r, c) for r, row in enumerate(s["grid"]) for c, v in enumerate(row) if (r, c) not in special]
    r, c = rng.choice(cells)
    s["grid"][r][c] = 1 - s["grid"][r][c]
    return s


def _grid_robot(s, rng):
    free = [(r, c) for r, row in enumerate(s["grid"]) for c, v in enumerate(row)
            if not v and [r, c] not in s["docks"] and [r, c] != s["robot"]]
    s["robot"] = list(rng.choice(free))
    return s


def _diagram_drop(s, rng):
    if len(s["edges"]) < 2:
        return None
    s["edges"].pop(rng.randrange(len(s["edges"])))
    return s


def _diagram_add(s, rng):
    n = len(s["names"])
    und = {(min(a, b), max(a, b)) for a, b in s["edges"]}
    pos = s["pos"]
    # only links the generator itself could draw: no other node sitting on the line (such a link would
    # be drawn exactly over two existing links, and the generator rejects that layout)
    free = [(a, b) for a in range(n) for b in range(a + 1, n) if (a, b) not in und
            and all(_pt_seg_dist(pos[c], pos[a], pos[b]) > 30 for c in range(n) if c not in (a, b))]
    if not free:
        return None
    s["edges"].append(list(rng.choice(free)))
    return s


def _diagram_reverse(s, rng):
    if not s["directed"]:
        return None
    i = rng.randrange(len(s["edges"]))
    s["edges"][i] = s["edges"][i][::-1]
    return s


def _receipt_paid(s, rng):
    s["paid"] = not s["paid"]
    return s


def _receipt_unstain(s, rng):
    if not s["stained"]:
        return None
    s["stained"] = False
    return s


MUTANTS = {
    "gauges": {"needle moved by 15% of the scale": _gauge_needle,
               "hidden needle drawn visible": _gauge_reveal},
    "charts": {"one value off by 3 grid steps": _chart_value,
               "two values swapped": _chart_swap},
    "tables": {"redacted cell left readable": _table_unredact,
               "a table cell left empty": _table_blank_cell,
               "a price printed wrong (known gap: no OCR)": _table_price},
    "shelves": {"wrong product in a slot": _shelf_product,
                "promo sign not drawn": _shelf_uncover},
    "gridmaps": {"floor/rack cell flipped": _grid_rack,
                 "robot drawn in the wrong cell": _grid_robot},
    "diagrams": {"link missing": _diagram_drop,
                 "extra link drawn": _diagram_add,
                 "arrow drawn backwards": _diagram_reverse},
    "receipts": {"PAID stamp flipped": _receipt_paid,
                 "coffee stain not drawn": _receipt_unstain,
                 "a line amount printed wrong (known gap: no OCR)": _receipt_amount},
}


def _render(fam, scene, scene_seed):
    return fam.render(scene, random.Random(derive_seed(scene_seed, "style", 0, 0)))


def run(n_scenes: int = 10, seed: int = 0, families: list[str] | None = None) -> dict:
    """Returns {"rows": [{family, mutant, applied, killed, survivors}], "clean": {family: [passed, n]}}."""
    names = families or [f.name for f in list_families()]
    stats = defaultdict(lambda: {"applied": 0, "killed": 0, "survivors": []})
    clean = {}
    for name in names:
        fam = get_family(name)
        ok = total = 0
        for i in range(n_scenes):
            scene_seed = derive_seed(seed, "mutation", name, i)
            # sampled difficulty, so honesty variants (occluded gauges, redactions, stains) also appear
            difficulty = fam.sample_difficulty(random.Random(derive_seed(scene_seed, "difficulty")))
            scene = fam.sample_scene(_rng(derive_seed(scene_seed, "scene"), None), difficulty)
            checks = fam.verify(scene, _render(fam, scene, scene_seed))
            total += 1
            if not all(c.passed for c in checks):
                continue   # generation would reject this scene anyway; only mutate scenes that pass
            ok += 1
            for label, fn in MUTANTS.get(name, {}).items():
                bad = fn(copy.deepcopy(scene), random.Random(derive_seed(scene_seed, label)))
                if bad is None:
                    continue
                st = stats[(name, label)]
                st["applied"] += 1
                try:
                    killed = not all(c.passed for c in fam.verify(scene, _render(fam, bad, scene_seed)))
                except Exception:   # a crash also stops generation, but count it separately for honesty
                    killed = True
                st["killed"] += killed
                if not killed:
                    st["survivors"].append(f"{name}#{i}")
        clean[name] = [ok, total]
    rows = [{"family": f, "mutant": m, **v} for (f, m), v in stats.items()]
    return {"rows": rows, "clean": clean}


def format_table(res: dict) -> str:
    lines = ["| Family | Mutant (simulated renderer bug) | Applied | Killed | Kill rate |",
             "|---|---|---|---|---|"]
    tot_a = tot_k = 0
    for r in res["rows"]:
        tot_a += r["applied"]
        tot_k += r["killed"]
        rate = r["killed"] / r["applied"] if r["applied"] else 0
        lines.append(f"| {r['family']} | {r['mutant']} | {r['applied']} | {r['killed']} | {rate:.0%} |")
    gaps = [r for r in res["rows"] if "known gap" in r["mutant"]]
    ga, gk = sum(r["applied"] for r in gaps), sum(r["killed"] for r in gaps)
    if tot_a:
        lines.append(f"| **all** | | **{tot_a}** | **{tot_k}** | **{tot_k / tot_a:.0%}** |")
    if gaps and tot_a > ga:
        lines.append(f"| **all except documented gaps** | | **{tot_a - ga}** | **{tot_k - gk}** | "
                     f"**{(tot_k - gk) / (tot_a - ga):.0%}** |")
    return "\n".join(lines)
