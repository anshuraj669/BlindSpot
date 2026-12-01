"""System diagrams: services connected by links or arrows (network / architecture diagrams).

Application: assistants that read architecture diagrams, network topologies and
data-flow charts during incident response, security reviews and onboarding.
Misreading a link means a wrong blast-radius estimate ("what breaks if the
database goes down?") or a missed data path in a security review.
"""

from __future__ import annotations

import math
import random
from collections import deque

from PIL import Image, ImageDraw

from blindspot.core.draw import color_dist, font
from blindspot.core.family import Family, register, coin
from blindspot.core.types import Check, Question, RenderResult

SS = 2
NAMES = ["web", "api", "auth", "db", "cache", "queue", "search", "cdn", "mail", "logs", "billing", "metrics",
         "storage", "gateway", "worker", "admin"]
NODE_W, NODE_H = 104, 44
W_CANVAS = {5: (760, 520), 8: (900, 620), 12: (1040, 720)}
EXTRA = {"sparse": 0.15, "dense": 0.5}
EDGE = (70, 74, 84)
FILLS = [(222, 235, 252), (226, 246, 232), (252, 240, 220), (238, 232, 250)]
BORDERS = [(40, 90, 170), (30, 120, 70), (170, 100, 20), (100, 60, 160)]
PAPER = [(255, 255, 255), (250, 250, 247)]
INK = (30, 30, 34)
ARROW_LEN = 16


def _inside(p, c, pad):
    return abs(p[0] - c[0]) <= NODE_W / 2 + pad and abs(p[1] - c[1]) <= NODE_H / 2 + pad


def _seg_points(a, b, step=4.0):
    L = math.dist(a, b)
    k = max(2, int(L / step))
    return [(a[0] + (b[0] - a[0]) * t / k, a[1] + (b[1] - a[1]) * t / k) for t in range(k + 1)]


def _exit_t(a, b):
    """Fraction along a->b where the segment leaves the box centred on a."""
    dx, dy = abs(b[0] - a[0]) or 1e-9, abs(b[1] - a[1]) or 1e-9
    return min(NODE_W / 2 / dx, NODE_H / 2 / dy)


def _pt_seg_dist(p, a, b):
    ax, ay, bx, by = *a, *b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)))
    return math.dist(p, (ax + t * dx, ay + t * dy))


def _bfs(adj: dict[int, set[int]], s: int) -> dict[int, int]:
    dist, q = {s: 0}, deque([s])
    while q:
        u = q.popleft()
        for v in sorted(adj[u]):
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


@register
class Diagrams(Family):
    name = "diagrams"
    version = "1"
    title = "System and network diagrams"
    application = "Assistants reading architecture, network and data-flow diagrams for incident response and reviews."
    why_errors_matter = ("A missed or invented link gives a wrong blast-radius estimate in an outage, or hides a "
                         "data path from a security review.")
    axes = {
        "n_nodes": [5, 8, 12],
        "density": ["sparse", "dense"],
        "edges": ["undirected", "directed"],
    }

    # ---------------------------------------------------------------- scene
    def sample_scene(self, rng: random.Random, difficulty: dict) -> dict:
        n = int(difficulty["n_nodes"])
        directed = difficulty["edges"] == "directed"
        Wc, Hc = W_CANVAS[n]
        for _ in range(500):
            names = rng.sample(NAMES, n)
            cols = math.ceil(math.sqrt(n * 1.6))
            rows = math.ceil(n / cols) + 1
            cells = rng.sample([(r, c) for r in range(rows) for c in range(cols)], n)
            cw, ch = (Wc - 120) / cols, (Hc - 110) / rows
            pos = [(round(60 + (c + 0.5) * cw + rng.uniform(-cw * 0.18, cw * 0.18), 1),
                    round(70 + (r + 0.5) * ch + rng.uniform(-ch * 0.15, ch * 0.15), 1)) for r, c in cells]
            edges = self._sample_edges(rng, pos, n, difficulty["density"])
            if edges is not None:
                break
        else:
            raise RuntimeError("could not lay out a diagram")
        if directed:
            edges = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in edges]
        return {"names": names, "pos": [list(p) for p in pos], "edges": [list(e) for e in edges],
                "directed": directed, "canvas": [Wc, Hc]}

    def _ok(self, pos, edges, a, b) -> bool:
        pa, pb = pos[a], pos[b]
        # must not pass through (or graze) any other node box
        pts = _seg_points(pa, pb)
        for k, c in enumerate(pos):
            if k not in (a, b) and any(_inside(p, c, 10) for p in pts):
                return False
        for (u, v) in edges:
            shared = {u, v} & {a, b}
            if shared:
                s = shared.pop()
                o1, o2 = (b if s == a else a), (v if s == u else u)
                a1 = math.atan2(pos[o1][1] - pos[s][1], pos[o1][0] - pos[s][0])
                a2 = math.atan2(pos[o2][1] - pos[s][1], pos[o2][0] - pos[s][0])
                diff = abs((a1 - a2 + math.pi) % (2 * math.pi) - math.pi)
                if diff < math.radians(18):
                    return False
            else:
                near = sum(_pt_seg_dist(p, pos[u], pos[v]) < 8 for p in pts)
                if near > 3:  # overlapping / collinear with another link
                    return False
        return True

    def _sample_edges(self, rng, pos, n, density):
        order = list(range(n))
        rng.shuffle(order)
        edges: list[tuple[int, int]] = []
        for i in range(1, n):
            a = order[i]
            prev = sorted(order[:i], key=lambda j: math.dist(pos[a], pos[j]))[:3]
            rng.shuffle(prev)
            for b in prev:
                if self._ok(pos, edges, a, b):
                    edges.append((min(a, b), max(a, b)))
                    break
            else:
                return None
        extra = round(n * EXTRA[density])
        cands = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in edges]
        cands.sort(key=lambda e: math.dist(pos[e[0]], pos[e[1]]))
        cands = cands[: n * 3]
        rng.shuffle(cands)
        for a, b in cands:
            if extra <= 0:
                break
            if self._ok(pos, edges, a, b):
                edges.append((a, b))
                extra -= 1
        return edges

    # ------------------------------------------------------------ questions
    def questions(self, scene: dict, rng: random.Random) -> list[Question]:
        names, edges, directed = scene["names"], [tuple(e) for e in scene["edges"]], scene["directed"]
        n = len(names)
        und = {i: set() for i in range(n)}
        out = {i: set() for i in range(n)}
        for a, b in edges:
            und[a].add(b)
            und[b].add(a)
            out[a].add(b)
        graph = out if directed else und
        link = "arrow" if directed else "link"
        qs: list[Question] = []

        i = rng.randrange(n)
        if directed:
            qs.append(Question(
                qtype="in_degree", text=f"In this diagram, how many arrows point into {names[i]}?",
                answer=sum(1 for a, b in edges if b == i), answer_type="integer", domain=(0, n - 1),
                skills=["counting", "perception.arrow_direction"],
            ))
        else:
            qs.append(Question(
                qtype="degree", text=f"In this diagram, how many other services is {names[i]} directly linked to?",
                answer=len(und[i]), answer_type="integer", domain=(0, n - 1),
                skills=["counting", "perception.line_tracing"],
            ))

        want = coin(rng, "adjacent")
        if directed:
            pairs = [(a, b) for a in range(n) for b in range(n) if a != b and (b in out[a]) == want]
            if not want:  # prefer reversed arrows: the link exists, but points the other way
                rev = [(b, a) for a, b in edges if a not in out[b]]
                if rev and rng.random() < 0.6:
                    pairs = rev
            a, b = rng.choice(pairs)
            text = f"Is there an arrow pointing from {names[a]} to {names[b]}?"
            skills = ["perception.line_tracing", "perception.arrow_direction"]
        else:
            pairs = [(a, b) for a in range(n) for b in range(a + 1, n) if (b in und[a]) == want]
            a, b = rng.choice(pairs)
            text = f"Is {names[a]} directly linked to {names[b]}?"
            skills = ["perception.line_tracing"]
        qs.append(Question(qtype="adjacent", text=text, answer=want, answer_type="boolean", skills=skills))

        hops = [(a, b, d) for a in range(n) for b, d in _bfs(graph, a).items() if d >= 2]
        if hops:
            a, b, dd = rng.choice(hops)
            follow = " following the arrow directions" if directed else ""
            qs.append(Question(
                qtype="hops", text=f"What is the fewest number of {link}s on a path from {names[a]} to {names[b]}{follow}?",
                answer=dd, answer_type="integer", domain=(1, n - 1),
                skills=["spatial.path_planning", "perception.line_tracing"]
                + (["perception.arrow_direction"] if directed else []),
            ))

        deg = sorted(((len(und[i]), i) for i in range(n)), reverse=True)
        if deg[0][0] - deg[1][0] >= 1:
            qs.append(Question(
                qtype="hub", text=f"Which service has the most {link}s attached to it"
                                  f"{' (arrows in or out)' if directed else ''}?",
                answer=names[deg[0][1]], answer_type="choice", choices=sorted(names),
                margin=deg[0][0] - deg[1][0], min_margin=1,
                skills=["counting", "reasoning.comparison", "perception.line_tracing"],
            ))

        if directed:
            want = coin(rng, "reachable")
            pairs = [(a, b) for a in range(n) for b in range(n)
                     if a != b and b not in out[a] and (b in _bfs(out, a)) == want]
            if pairs:
                a, b = rng.choice(pairs)
                qs.append(Question(
                    qtype="reachable", text=f"Following the arrows, can data flow from {names[a]} to {names[b]}?",
                    answer=want, answer_type="boolean",
                    skills=["spatial.connectivity", "perception.arrow_direction"],
                ))
        return qs

    # --------------------------------------------------------------- render
    def render(self, scene: dict, style_rng: random.Random) -> RenderResult:
        S = SS
        Wc, Hc = scene["canvas"]
        pos = [tuple(p) for p in scene["pos"]]
        paper = style_rng.choice(PAPER)
        k = style_rng.randrange(len(FILLS))
        fill, border = FILLS[k], BORDERS[k]
        img = Image.new("RGB", (Wc * S, Hc * S), paper)
        d = ImageDraw.Draw(img)
        d.text((30 * S, 28 * S), style_rng.choice(["System architecture", "Service map", "Production topology"]),
               font=font(20 * S), fill=INK, anchor="lm")

        for a, b in scene["edges"]:
            pa, pb = pos[a], pos[b]
            t0, t1 = _exit_t(pa, pb), 1 - _exit_t(pb, pa)
            p0 = (pa[0] + (pb[0] - pa[0]) * t0, pa[1] + (pb[1] - pa[1]) * t0)
            p1 = (pa[0] + (pb[0] - pa[0]) * t1, pa[1] + (pb[1] - pa[1]) * t1)
            d.line([(p0[0] * S, p0[1] * S), (p1[0] * S, p1[1] * S)], fill=EDGE, width=3 * S)
            if scene["directed"]:
                ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                tip = p1
                l1 = (tip[0] - ARROW_LEN * math.cos(ang - 0.42), tip[1] - ARROW_LEN * math.sin(ang - 0.42))
                l2 = (tip[0] - ARROW_LEN * math.cos(ang + 0.42), tip[1] - ARROW_LEN * math.sin(ang + 0.42))
                d.polygon([(tip[0] * S, tip[1] * S), (l1[0] * S, l1[1] * S), (l2[0] * S, l2[1] * S)], fill=EDGE)

        for name, (x, y) in zip(scene["names"], pos):
            d.rounded_rectangle([(x - NODE_W / 2) * S, (y - NODE_H / 2) * S, (x + NODE_W / 2) * S, (y + NODE_H / 2) * S],
                                radius=10 * S, fill=fill, outline=border, width=2 * S)
            d.text((x * S, y * S), name, font=font(17 * S), fill=INK, anchor="mm")

        img = img.resize((Wc, Hc), Image.LANCZOS)
        return RenderResult(img, {"pos": [list(p) for p in pos], "background": paper, "min_text_px": 17})

    # --------------------------------------------------------------- verify
    def verify(self, scene: dict, render: RenderResult) -> list[Check]:
        """Trace every pair of nodes in the pixels: a drawn line must exist exactly
        where the scene says there is a link, and for arrows the head must sit at
        the target end."""
        img = render.image.convert("RGB")
        px = img.load()
        pos = [tuple(p) for p in render.meta["pos"]]
        n = len(pos)
        edges = {tuple(e) for e in scene["edges"]}
        und = {(min(a, b), max(a, b)) for a, b in edges}

        def ink(p):
            return color_dist(px[int(p[0]), int(p[1])], EDGE) < 80

        def line_frac(a, b):
            pts = [p for p in _seg_points(pos[a], pos[b], 3.0)
                   if not any(_inside(p, c, 6) for c in pos)]
            return (sum(ink(p) for p in pts) / len(pts)) if pts else None

        missing, phantom, flipped = [], [], []
        for a in range(n):
            for b in range(a + 1, n):
                f = line_frac(a, b)
                if f is None:
                    continue
                if (a, b) in und and f < 0.9:
                    missing.append(f"{a}-{b}:{f:.2f}")
                elif (a, b) not in und:
                    # ignore stretches that run along real links (collinear nodes, crossings)
                    pts = [p for p in _seg_points(pos[a], pos[b], 3.0)
                           if not any(_inside(p, c, 6) for c in pos)
                           and all(_pt_seg_dist(p, pos[u], pos[v]) > 6 for u, v in und)]
                    g = sum(ink(p) for p in pts) / len(pts) if len(pts) >= 5 else 0.0
                    if g > 0.5:
                        phantom.append(f"{a}-{b}:{g:.2f}")
        if scene["directed"]:
            for a, b in edges:
                pa, pb = pos[a], pos[b]
                L = math.dist(pa, pb)
                ux, uy = (pb[0] - pa[0]) / L, (pb[1] - pa[1]) / L

                def head_mass(t):
                    cx, cy = pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t
                    cx, cy = cx - ux * ARROW_LEN * 0.5 * (1 if t > 0.5 else -1), cy - uy * ARROW_LEN * 0.5 * (1 if t > 0.5 else -1)
                    return sum(ink((cx + dx, cy + dy)) for dx in range(-5, 6) for dy in range(-5, 6))

                at_target = head_mass(1 - _exit_t(pb, pa))
                at_source = head_mass(_exit_t(pa, pb))
                if at_target <= at_source * 1.3:
                    flipped.append(f"{a}->{b}")
        return [Check("cv_links_present", not missing, ", ".join(missing[:5]) or f"{len(und)} links traced"),
                Check("cv_no_phantom_links", not phantom, ", ".join(phantom[:5]) or "no unexpected lines"),
                Check("cv_arrow_directions", not flipped, ", ".join(flipped[:5]) or
                      ("n/a" if not scene["directed"] else "all arrowheads at target"))]
