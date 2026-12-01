"""Warehouse floor maps: a grid of aisles and racks with a robot and numbered docks.

Application: robots and planning assistants that read facility maps and floor
plans to plan routes (warehouses, hospitals, factories). Reading the map wrong
means a robot plans through a rack, or reports a dock as reachable when it is
walled off.
"""

from __future__ import annotations

import random
from collections import deque

from PIL import Image, ImageDraw

from blindspot.core.draw import color_dist, font
from blindspot.core.family import Family, register, coin
from blindspot.core.types import Check, Question, RenderResult

SS = 2
DENSITY = {"low": 0.15, "high": 0.28}
FLOOR = [(242, 242, 236), (236, 241, 246), (248, 246, 240)]
RACK = (62, 66, 76)
ROBOT = (30, 110, 230)
DOCK = (235, 135, 20)
LINE = (200, 200, 204)
INK = (30, 30, 34)
COLS = "ABCDEFGHIJKL"


def cell_name(r: int, c: int) -> str:
    return f"{COLS[c]}{r + 1}"


def bfs(grid: list[list[int]], start: tuple[int, int]) -> dict[tuple[int, int], int]:
    R, C = len(grid), len(grid[0])
    dist = {start: 0}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C and not grid[nr][nc] and (nr, nc) not in dist:
                dist[(nr, nc)] = dist[(r, c)] + 1
                q.append((nr, nc))
    return dist


@register
class GridMaps(Family):
    name = "gridmaps"
    version = "1"
    title = "Warehouse floor maps"
    application = "Robots and planning assistants reading facility maps to plan routes between docks."
    why_errors_matter = ("Misreading the map means planning a route through a rack or sending a robot to a "
                         "dock that is walled off; spatial reasoning errors are silent until something collides.")
    axes = {
        "grid_size": [6, 9, 12],
        "rack_density": ["low", "high"],
        "n_docks": [2, 4],
    }

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["grid_size"])
        k = int(difficulty["n_docks"])
        dens = DENSITY[difficulty["rack_density"]]
        want_blocked = coin(rng, "reachable")  # keeps reachable yes/no balanced
        for _ in range(2000):
            grid = [[int(rng.random() < dens) for _ in range(n)] for _ in range(n)]
            free = [(r, c) for r in range(n) for c in range(n) if not grid[r][c]]
            if len(free) < k + 6:
                continue
            robot, *docks = rng.sample(free, k + 1)
            if want_blocked:
                # Wall off one dock: rack on all of its in-grid neighbours.
                dr, dc = docks[-1]
                for nr, nc in ((dr + 1, dc), (dr - 1, dc), (dr, dc + 1), (dr, dc - 1)):
                    if 0 <= nr < n and 0 <= nc < n:
                        grid[nr][nc] = 1
                if robot in [(dr + 1, dc), (dr - 1, dc), (dr, dc + 1), (dr, dc - 1)] or \
                        any(d in [(dr + 1, dc), (dr - 1, dc), (dr, dc + 1), (dr, dc - 1)] for d in docks[:-1]):
                    continue
            dist = bfs(grid, robot)
            reach = [d for d in docks if d in dist]
            n_blocked = k - len(reach)
            if n_blocked != int(want_blocked) or not reach:
                continue
            if any(dist[d] < 2 for d in reach):
                continue
            break
        else:
            raise RuntimeError("could not sample a valid map")
        return {"grid": grid, "robot": list(robot), "docks": [list(d) for d in docks],
                "dist": [dist.get(tuple(d)) for d in docks]}

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        grid, docks, dist = scene["grid"], scene["docks"], scene["dist"]
        n = len(grid)
        names = [f"Dock {i + 1}" for i in range(len(docks))]
        move_rule = ("moving one cell at a time up, down, left or right and never entering a rack (dark) cell")
        qs: list[Question] = []

        reach = [i for i, x in enumerate(dist) if x is not None]
        i = rng.choice(reach)
        qs.append(Question(
            qtype="shortest_path",
            text=f"On this warehouse map, {move_rule}, what is the fewest number of moves for the robot to reach {names[i]}?",
            answer=dist[i], answer_type="integer", domain=(1, n * n),
            skills=["spatial.path_planning", "counting"],
        ))

        blocked = [i for i, x in enumerate(dist) if x is None]
        i = blocked[0] if blocked else rng.choice(reach)
        qs.append(Question(
            qtype="reachable",
            text=f"On this warehouse map, {move_rule}, can the robot reach {names[i]}?",
            answer=dist[i] is not None, answer_type="boolean",
            skills=["spatial.connectivity"],
        ))

        if len(reach) >= 2:
            order = sorted(reach, key=lambda j: dist[j])
            margin = dist[order[1]] - dist[order[0]]
            if margin >= 2:
                qs.append(Question(
                    qtype="nearest_dock",
                    text=f"{move_rule.capitalize()}, which dock can the robot reach in the fewest moves?",
                    answer=names[order[0]], answer_type="choice", choices=list(names),
                    margin=margin, min_margin=2, skills=["spatial.path_planning", "reasoning.comparison"],
                ))

        r = rng.randrange(n)
        qs.append(Question(
            qtype="count_racks_row", text=f"How many rack (dark) cells are in row {r + 1}?",
            answer=sum(grid[r]), answer_type="integer", domain=(0, n),
            skills=["counting", "spatial.grid_coordinates"],
        ))

        want = coin(rng, "cell_is_rack")
        special = {tuple(scene["robot"])} | {tuple(d) for d in docks}
        cells = [(r, c) for r in range(n) for c in range(n) if (r, c) not in special and bool(grid[r][c]) == want]
        r, c = rng.choice(cells)
        qs.append(Question(
            qtype="cell_is_rack", text=f"Is cell {cell_name(r, c)} a rack (dark) cell?",
            answer=want, answer_type="boolean", skills=["spatial.grid_coordinates"],
        ))
        return qs

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        S = SS
        grid = scene["grid"]
        n = len(grid)
        cell = 56 if n <= 9 else 46
        x0, y0 = 60, 60
        W, H = x0 + n * cell + 30, y0 + n * cell + 70
        W = max(W, 470)
        floor = style_rng.choice(FLOOR)
        img = Image.new("RGB", (W * S, H * S), floor)
        d = ImageDraw.Draw(img)

        for c in range(n):
            d.text(((x0 + (c + 0.5) * cell) * S, (y0 - 20) * S), COLS[c], font=font(16 * S), fill=INK, anchor="mm")
        for r in range(n):
            d.text(((x0 - 22) * S, (y0 + (r + 0.5) * cell) * S), str(r + 1), font=font(16 * S), fill=INK, anchor="mm")
            for c in range(n):
                box = [(x0 + c * cell) * S, (y0 + r * cell) * S, (x0 + (c + 1) * cell) * S, (y0 + (r + 1) * cell) * S]
                d.rectangle(box, fill=RACK if grid[r][c] else floor, outline=LINE, width=S)

        def center(rc):
            return x0 + (rc[1] + 0.5) * cell, y0 + (rc[0] + 0.5) * cell

        cx, cy = center(scene["robot"])
        rad = cell * 0.36
        d.ellipse([(cx - rad) * S, (cy - rad) * S, (cx + rad) * S, (cy + rad) * S], fill=ROBOT)
        d.text((cx * S, cy * S), "R", font=font(18 * S), fill=(255, 255, 255), anchor="mm")
        for i, dk in enumerate(scene["docks"]):
            cx, cy = center(dk)
            d.rectangle([(cx - rad) * S, (cy - rad) * S, (cx + rad) * S, (cy + rad) * S], fill=DOCK)
            d.text((cx * S, cy * S), str(i + 1), font=font(18 * S), fill=(255, 255, 255), anchor="mm")

        # legend
        ly = y0 + n * cell + 35
        lx = x0
        for label, col, shape in (("rack", RACK, "sq"), ("robot", ROBOT, "ci"), ("dock (number)", DOCK, "sq")):
            box = [lx * S, (ly - 9) * S, (lx + 18) * S, (ly + 9) * S]
            (d.ellipse if shape == "ci" else d.rectangle)(box, fill=col)
            d.text(((lx + 26) * S, ly * S), label, font=font(16 * S), fill=INK, anchor="lm")
            lx += 40 + len(label) * 9 + 20

        img = img.resize((W, H), Image.LANCZOS)
        meta = {"origin": [x0, y0], "cell": cell, "n": n, "floor": floor, "background": floor, "min_text_px": 16}
        return RenderResult(img, meta)

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Re-read the map from pixels: classify each cell by its dominant colour
        (floor / rack / robot / dock) and compare with the scene grid."""
        img = render.image.convert("RGB")
        px = img.load()
        m = render.meta
        (x0, y0), cell, n = m["origin"], m["cell"], m["n"]
        palette = {"floor": m["floor"], "rack": RACK, "robot": ROBOT, "dock": DOCK}
        truth = [["rack" if v else "floor" for v in row] for row in scene["grid"]]
        rr, rc = scene["robot"]
        truth[rr][rc] = "robot"
        for dr, dc in scene["docks"]:
            truth[dr][dc] = "dock"
        wrong, seen_grid = [], [[0] * n for _ in range(n)]
        for r in range(n):
            for c in range(n):
                votes = dict.fromkeys(palette, 0)
                for y in range(int(y0 + r * cell + cell * 0.2), int(y0 + (r + 1) * cell - cell * 0.2), 2):
                    for x in range(int(x0 + c * cell + cell * 0.2), int(x0 + (c + 1) * cell - cell * 0.2), 2):
                        p = px[x, y]
                        best = min(palette, key=lambda k: color_dist(p, palette[k]))
                        if color_dist(p, palette[best]) < 50:
                            votes[best] += 1
                seen = max(votes, key=votes.get)
                seen_grid[r][c] = int(seen == "rack")
                if seen != truth[r][c]:
                    wrong.append(f"{cell_name(r, c)}: saw {seen}, truth {truth[r][c]}")
        # Independent path check: shortest paths recomputed from the pixel-read grid.
        dist = bfs(seen_grid, (rr, rc))
        path_ok = all(dist.get(tuple(dk)) == want for dk, want in zip(scene["docks"], scene["dist"]))
        return [Check("cv_cells_match", not wrong, "; ".join(wrong[:5]) or f"all {n * n} cells match"),
                Check("path_lengths_consistent", path_ok, str(scene["dist"]))]
