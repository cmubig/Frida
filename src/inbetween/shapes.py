"""Shapes the animator animates, and brush strokes attached to them.

The animator works in an object view (like ToonSquid / After Effects): filled shapes
(polygons, ellipses) and lines (recorded freehand pen paths), each with the same points
at every keyframe, tweened between keys. "Convert to strokes" turns each shape at its
first keyframe into FRIDA strokes:

    fill   a mass of strokes inside the outline, in a style:
             hatch    parallel strokes in one direction
             contour  strokes following the outline, ring inside ring
             dabs     short strokes scattered inside
    line   the recorded path, split into robot strokes where one stroke can't follow it
           (inbetween.fit.fit_mark), e.g. a cloud drawn in one motion -> its bumps

Every stroke is ATTACHED to its shape, so it goes wherever the shape goes:

    fill strokes  each path point stored as mean value coordinates (Floater 2003) of the
                  outline at the reference key: a weighted mix of the outline's points
    line strokes  each path point stored as a position along the line (segment index +
                  fraction), so a stroke covers the same stretch of the line on every frame

On any frame the shape's points are tweened, each stroke's path points are recomputed from
them, and the stroke is refitted to those points as a similarity (move, turn, scale), so
its brush width (pressure) never changes. Stroke i is the same stroke on every frame
(correspondence by construction).

When a fill shrinks, its strokes either drop out to keep the density (mode "drop") or all
stay and get shorter with the shape (mode "shrink"). Tested on a squashing ball: dropping
leaves stripes and holes in hatching (a regular pattern shows every missing stroke) but
looks solid with dabs, so "auto" (default) drops dabs and shrinks hatch / contour. Dropping
ranks strokes once in farthest-point order (an even spread survives at any count); the
stroke on the edge of the count is drawn off partially (shortened), so strokes leave one
at a time instead of popping.

Stroke edits made in the stroke view (move, turn, scale about the stroke's centre) are
stored in the rest space and applied before attaching (see `convert`), so an edited stroke
stays part of the mass. The rest outline (`bind`) is the outline at conversion time, not a
key: editing any key, the first included, moves the strokes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .render import Renderer
from .strokes import Stroke, stroke_tensors

STYLES = ("hatch", "contour", "dabs")


# ---------------------------------------------------------------- geometry ---
def ellipse(cx: float, cy: float, rx: float, ry: float, n: int = 24) -> List[List[float]]:
    """Outline points (canvas proportions x, y) of an ellipse."""
    return [[cx + rx * math.cos(2 * math.pi * i / n), cy + ry * math.sin(2 * math.pi * i / n)] for i in range(n)]


def to_m(r: Renderer, pts) -> np.ndarray:
    """Canvas proportions (x, y) -> isotropic canvas meters (x, y) (as Renderer.to_metric)."""
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    return P / np.array([float(r.model.x_m), float(r.model.y_m)])


def from_m(r: Renderer, P: np.ndarray) -> np.ndarray:
    return np.asarray(P, np.float64) * np.array([float(r.model.x_m), float(r.model.y_m)])


def area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def inside(P: np.ndarray, q: np.ndarray) -> bool:
    x, y = q
    c = False
    n = len(P)
    for i in range(n):
        x0, y0 = P[i]
        x1, y1 = P[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            c = not c
    return c


def mean_value_coords(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Mean value coordinates (Floater 2003) of points Q (k, 2) w.r.t. polygon P (n, 2):
    (k, n) weights summing to 1 with sum_i w_i P_i = q. Smooth inside the polygon and
    well defined just outside it, so strokes reaching slightly past the outline work."""
    out = np.zeros((len(Q), len(P)))
    for j, q in enumerate(Q):
        d = P - q
        r = np.linalg.norm(d, axis=1)
        hit = np.nonzero(r < 1e-12)[0]
        if len(hit):
            out[j, hit[0]] = 1.0
            continue
        nxt = np.roll(d, -1, axis=0)
        cross = d[:, 0] * nxt[:, 1] - d[:, 1] * nxt[:, 0]
        dot = (d * nxt).sum(1)
        ang = np.arctan2(cross, dot)  # signed angle at q between P_i and P_{i+1}
        t = np.tan(ang / 2)
        w = (np.roll(t, 1) + t) / r
        s = w.sum()
        out[j] = w / s if abs(s) > 1e-12 else np.full(len(P), 1.0 / len(P))
    return out


def line_param(L: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Position along polyline L of the nearest point to each q: segment index + fraction."""
    out = np.zeros(len(Q))
    a, b = L[:-1], L[1:]
    ab = b - a
    l2 = np.maximum((ab ** 2).sum(1), 1e-18)
    for j, q in enumerate(Q):
        t = np.clip(((q - a) * ab).sum(1) / l2, 0, 1)
        dist = ((a + ab * t[:, None] - q) ** 2).sum(1)
        i = int(np.argmin(dist))
        out[j] = i + t[i]
    return out


def line_at(L: np.ndarray, u: np.ndarray) -> np.ndarray:
    i = np.clip(np.floor(u).astype(int), 0, len(L) - 2)
    f = (u - i)[:, None]
    return L[i] * (1 - f) + L[i + 1] * f


def farthest_point_order(C: np.ndarray, seed: int = 0) -> List[int]:
    """Order points so every prefix is spread evenly (dropping from the end keeps an even mass)."""
    if len(C) == 0:
        return []
    order = [int(np.argmin(((C - C.mean(0)) ** 2).sum(1)))]
    d = ((C - C[order[0]]) ** 2).sum(1)
    while len(order) < len(C):
        i = int(np.argmax(d))
        order.append(i)
        d = np.minimum(d, ((C - C[i]) ** 2).sum(1))
    return order


# ---------------------------------------------------------- stroke making ---
def stroke_points(r: Renderer, s: Stroke) -> np.ndarray:
    """A stroke's path (32 points) in paper meters (x, y)."""
    with torch.no_grad():
        yx = r.path_canvas(stroke_tensors(s, r.device)).detach().cpu().numpy()
    return to_m(r, yx[:, ::-1])


def place_similar(r: Renderer, s: Stroke, src: np.ndarray, dst: np.ndarray, scale: bool = True) -> Stroke:
    """The stroke moved, turned and scaled (a similarity) so its path points src (meters)
    land as close as possible on dst. Pressure (brush width) is unchanged.

    Closed form, no optimization: a FRIDA stroke's path is its stroke-local shape turned by
    `a` and moved to (xt, yt), so a move and turn of the path is exactly a new pose: the best
    rigid motion src -> dst (Procrustes) with turn theta gives anchor' = c_dst + R(theta)
    (anchor - c_src) and a' = a - theta (FRIDA's `a` turns counterclockwise on screen, y
    down). Scaling goes through the corner points, which scales the path only nearly
    linearly (fillet and clamp details), so the scaled stroke's actual path is measured, its
    scale corrected once, and then placed rigidly. Exact for moves and turns; scaled strokes
    are within a fraction of a millimetre."""
    cs, cd = src.mean(0), dst.mean(0)
    A, B = src - cs, dst - cd
    na, nb = float((A ** 2).sum()), float((B ** 2).sum())
    if scale and na > 1e-18:
        k = math.sqrt(nb / na)
        if abs(k - 1.0) > 1e-4:
            n = s.copy()
            n.vertices = [[v[0] * k, v[1] * k] for v in s.vertices]
            P1 = stroke_points(r, n)
            spread = float(((P1 - P1.mean(0)) ** 2).sum())
            if spread > 1e-18 and abs(math.sqrt(nb / spread) - 1) > 1e-3:  # correct the scale once
                k2 = math.sqrt(nb / spread)
                n.vertices = [[v[0] * k2, v[1] * k2] for v in n.vertices]
                P1 = stroke_points(r, n)
            return place_similar(r, n, P1, dst, scale=False)
    th = math.atan2(float((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum()), float((A * B).sum())) if na > 1e-18 else 0.0
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    anchor = to_m(r, [[s.xt, s.yt]])[0]
    n = s.copy()
    (n.xt, n.yt) = from_m(r, (cd + R @ (anchor - cs))[None])[0].tolist()
    n.a = s.a - th
    n.color = list(s.color)
    return n


def straight_stroke(r: Renderer, p0: np.ndarray, p1: np.ndarray, z: float, color, sid: str) -> Stroke:
    """A straight stroke from p0 to p1 (meters)."""
    L = float(np.linalg.norm(p1 - p0))
    s = Stroke(id=sid, vertices=[[0.0, 0.0], [L / 3, 0.0], [2 * L / 3, 1e-5], [L, 0.0]], kappa=[0.5, 0.5],
               z=[z] * 4, xt=0.5, yt=0.5, a=0.0, color=list(color))
    dst = p0 + (p1 - p0) * np.linspace(0, 1, 32)[:, None]
    return place_similar(r, s, stroke_points(r, s), dst)


def curved_stroke(r: Renderer, pts_m: np.ndarray, z: float, color, sid: str) -> Optional[Stroke]:
    """One FRIDA stroke following a short curve (meters), via the mark fitter."""
    from .fit import fit_stroke
    s, _ = fit_stroke(from_m(r, pts_m).tolist(), [z] * len(pts_m), r, iters=60, color=list(color))
    s.id = sid
    s.z = [z] * 4
    return s


def _clip_line(P: np.ndarray, origin: np.ndarray, d: np.ndarray, n: np.ndarray, off: float) -> List[Tuple[float, float]]:
    """Intervals (along d) where the line origin + off*n + t*d is inside polygon P."""
    ts = []
    q0 = origin + off * n
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        den = d[0] * e[1] - d[1] * e[0]
        if abs(den) < 1e-15:
            continue
        w = a - q0
        t = (w[0] * e[1] - w[1] * e[0]) / den
        u = (w[0] * d[1] - w[1] * d[0]) / den
        if 0 <= u < 1:
            ts.append(t)
    ts.sort()
    return [(ts[i], ts[i + 1]) for i in range(0, len(ts) - 1, 2)]


def fill_strokes(r: Renderer, outline: Sequence[Sequence[float]], style: str = "hatch", color=(0.9, 0.4, 0.1),
                 spacing_mm: Optional[float] = None, max_len_mm: float = 30.0, angle_deg: float = 30.0,
                 z: float = 0.7, prefix: str = "f", seed: int = 0) -> List[Stroke]:
    """Strokes filling an outline (canvas proportions), in one of STYLES. Spacing defaults
    to 85% of the brush's painted width at pressure z, so neighbors just overlap."""
    if style not in STYLES:
        raise ValueError(f"fill style {style!r}: use one of {STYLES}")
    if spacing_mm is None:  # the brush width at this pressure, measured once per renderer
        from .fit import painted_width_mm
        widths = r.__dict__.setdefault("_painted_width_mm", {})
        if z not in widths:
            widths[z] = painted_width_mm(r, z)
        spacing_mm = 0.85 * widths[z]
    P = to_m(r, outline)
    sp, Lmax = spacing_mm / 1000, max_len_mm / 1000
    rng = np.random.default_rng(seed)
    out: List[Stroke] = []
    c = P.mean(0)
    if style == "hatch":
        th = math.radians(angle_deg)
        d, n = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        proj = (P - c) @ n
        k = 0
        for off in np.arange(proj.min() + sp / 2, proj.max(), sp):
            for t0, t1 in _clip_line(P, c, d, n, off):
                t0, t1 = t0 + sp * 0.3, t1 - sp * 0.3  # stay a little inside the outline
                if t1 - t0 < sp:
                    continue
                pieces = max(1, math.ceil((t1 - t0) / Lmax))
                edges = np.linspace(t0, t1, pieces + 1)
                for a, b in zip(edges[:-1], edges[1:]):
                    q0 = c + off * n + a * d
                    q1 = c + off * n + b * d
                    out.append(straight_stroke(r, q0, q1, z, _jit(color, rng), f"{prefix}{k}"))
                    k += 1
    elif style == "contour":
        k = 0
        rings = int(max(1, (np.linalg.norm(P - c, axis=1).min()) / sp))
        for j in range(rings):
            f = 1 - (j + 0.5) / rings
            ring = c + (P - c) * f
            ring = np.vstack([ring, ring[:1]])
            seg = np.linalg.norm(np.diff(ring, axis=0), axis=1)
            total = seg.sum()
            pieces = max(2, math.ceil(total / Lmax))
            cum = np.concatenate([[0], np.cumsum(seg)])
            first = None  # pieces of one ring are nearly the same curve: fit the first, place copies
            for i in range(pieces):
                s0, s1 = total * i / pieces, total * (i + 1) / pieces
                ss = np.linspace(s0, s1, 32)
                pts = np.stack([np.interp(ss, cum, ring[:, 0]), np.interp(ss, cum, ring[:, 1])], 1)
                if first is None:
                    st = curved_stroke(r, pts[::3], z, _jit(color, rng), f"{prefix}{k}")
                    if st is None:
                        continue
                    first = (st, stroke_points(r, st))
                else:
                    st = place_similar(r, first[0], first[1], pts)
                    st.id, st.color = f"{prefix}{k}", _jit(color, rng)
                out.append(st)
                k += 1
    else:  # dabs
        lo, hi = P.min(0), P.max(0)
        need = max(3, int(1.4 * area(P) / (2.5 * sp * sp)))
        tries, k = 0, 0
        L = min(Lmax, 2.5 * sp)
        base = rng.uniform(0, math.pi)
        while k < need and tries < need * 30:
            tries += 1
            q = rng.uniform(lo, hi)
            if not inside(P, q):
                continue
            th = base + rng.normal(0, 0.35)
            d = np.array([math.cos(th), math.sin(th)]) * L / 2
            out.append(straight_stroke(r, q - d, q + d, z, _jit(color, rng), f"{prefix}{k}"))
            k += 1
    return out


def _jit(color, rng, amt=0.04):
    return np.clip(np.asarray(color, float) + rng.normal(0, amt, 3), 0, 1).tolist()


def line_strokes(r: Renderer, path: Sequence[Sequence[float]], color=(0.05, 0.05, 0.05), z: float = 0.6,
                 prefix: str = "l") -> List[Stroke]:
    """A recorded pen path split into robot strokes (as when drawing in the editor)."""
    from .fit import fit_mark
    pieces = fit_mark([list(p) for p in path], [z] * len(path), r, color=list(color))
    out = []
    for i, (s, _) in enumerate(pieces):
        s.id = f"{prefix}{i}"
        out.append(s)
    return out


# ---------------------------------------------------------------- binding ---
@dataclass
class Shape:
    id: str
    kind: str                                   # "fill" | "line"
    keys: Dict[int, List[List[float]]]          # frame -> points (canvas proportions x, y)
    color: List[float] = field(default_factory=lambda: [0.9, 0.4, 0.1])
    style: str = "hatch"
    spacing_mm: Optional[float] = None
    angle_deg: float = 30.0
    shrink: str = "auto"                        # "auto" | "drop" | "shrink"
    bind: Optional[List[List[float]]] = None    # outline the strokes were made on (default: first key)

    def rest(self) -> List[List[float]]:
        return self.bind if self.bind else self.keys[min(self.keys)]

    def shrink_mode(self) -> str:
        """auto: patterned fills (hatch, contour) shrink, since a missing stroke leaves a
        visible stripe; dabs drop out, since their irregular overlap hides a leaving stroke."""
        if self.shrink != "auto":
            return self.shrink
        return "drop" if self.style == "dabs" else "shrink"

    def at(self, f: float, ease=None, timing: Optional[dict] = None) -> List[List[float]]:
        """The shape's points at frame f, tweened between its keys: eased by `ease` (a function
        of t), or by the span's entry in `timing` (the document's eases / spacing charts)."""
        ks = sorted(self.keys)
        if f <= ks[0]:
            return self.keys[ks[0]]
        if f >= ks[-1]:
            return self.keys[ks[-1]]
        for a, b in zip(ks[:-1], ks[1:]):
            if a <= f <= b:
                t = (f - a) / (b - a)
                if ease:
                    t = ease(t)
                elif timing and f"{a}-{b}" in timing:
                    from .interpolate import ease_fn
                    t = ease_fn(timing[f"{a}-{b}"])(t)
                A, B = np.asarray(self.keys[a]), np.asarray(self.keys[b])
                return (A * (1 - t) + B * t).tolist()
        raise AssertionError

    @staticmethod
    def from_dict(d: dict) -> "Shape":
        keys = {int(k): [[float(x), float(y)] for x, y in v] for k, v in d["keys"].items()}
        if not keys:
            raise ValueError(f"shape {d.get('id')!r} has no keys")
        bind = [[float(x), float(y)] for x, y in d["bind"]] if d.get("bind") else None
        n = {len(v) for v in keys.values()} | ({len(bind)} if bind else set())
        if len(n) != 1:
            raise ValueError(f"shape {d.get('id')!r}: every key needs the same number of points, got {sorted(n)}")
        return Shape(id=str(d["id"]), kind=d.get("kind", "fill"), keys=keys, color=list(d.get("color", [0.9, 0.4, 0.1])),
                     style=d.get("style", "hatch"), spacing_mm=d.get("spacing_mm"), angle_deg=float(d.get("angle_deg", 30.0)),
                     shrink=d.get("shrink", "auto"), bind=bind)


@dataclass
class Bound:
    """Strokes made from a shape at its reference key, attached to it."""
    shape: Shape
    strokes: List[Stroke]
    coords: List[np.ndarray]     # per stroke: (32, n) mean value coords, or (32,) line params
    rest: List[np.ndarray]       # per stroke: its path at the reference key (meters)
    rank: List[int]              # drop order (fills): rank[i] = position of stroke i
    ref_area: float = 0.0


def convert(r: Renderer, shape: Shape, strokes: Optional[List[Stroke]] = None, seed: int = 0,
            offsets: Optional[Dict[str, dict]] = None) -> Bound:
    """Make (or take) the shape's strokes on its rest outline (`bind`, else its first key) and
    attach them to it. `offsets` are the artist's stroke edits, applied to the strokes at rest
    BEFORE attaching: an edited stroke is part of the mass and deforms with the shape like
    every other stroke, on every frame, whichever key is edited later."""
    pts = shape.rest()
    if strokes is None:
        if shape.kind == "fill":
            strokes = fill_strokes(r, pts, shape.style, shape.color, shape.spacing_mm, angle_deg=shape.angle_deg,
                                   prefix=f"{shape.id}.", seed=seed)
        else:
            strokes = line_strokes(r, pts, shape.color, prefix=f"{shape.id}.")
    if offsets:
        strokes = [apply_offset(r, st, offsets[st.id]) if st.id in offsets else st for st in strokes]
    P = to_m(r, pts)
    rest = [stroke_points(r, s) for s in strokes]
    if shape.kind == "fill":
        coords = [mean_value_coords(P, q) for q in rest]
        order = farthest_point_order(np.array([q.mean(0) for q in rest]) if rest else np.zeros((0, 2)), seed)
        rank = [0] * len(strokes)
        for pos, i in enumerate(order):
            rank[i] = pos
        return Bound(shape, strokes, coords, rest, rank, area(P))
    coords = [line_param(P, q) for q in rest]
    return Bound(shape, strokes, coords, rest, list(range(len(strokes))), 0.0)


def strokes_at(r: Renderer, b: Bound, f: float, ease=None, timing: Optional[dict] = None) -> List[Stroke]:
    """The bound strokes placed on the shape at frame f (dropped strokes omitted)."""
    P = to_m(r, b.shape.at(f, ease, timing))
    n = len(b.strokes)
    keep = float(n)
    if b.shape.kind == "fill" and b.shape.shrink_mode() == "drop" and b.ref_area > 0:
        keep = min(1.0, area(P) / b.ref_area) * n
    out = []
    for i, s in enumerate(b.strokes):
        part = min(1.0, keep - b.rank[i])  # 1 = whole, 0..1 = being drawn off, <= 0 = gone
        if part <= 0.02:
            continue
        dst = b.coords[i] @ P if b.shape.kind == "fill" else line_at(P, b.coords[i])
        src = b.rest[i]
        if part < 1.0:  # draw it off from its end: keep the first `part` of its length
            idx = np.linspace(0, 31 * part, 32)
            dst = np.stack([np.interp(idx, np.arange(32), dst[:, k]) for k in range(2)], 1)
            s = shorten(s, part)
            src = stroke_points(r, s)
        out.append(place_similar(r, s, src, dst))
    return out


def shorten(s: Stroke, part: float) -> Stroke:
    """The first `part` of a stroke's length (corner points pulled back toward its start)."""
    n = s.copy()
    V = np.asarray(s.vertices, float)
    n.vertices = (V[0] + (V - V[0]) * part).tolist()
    return n


def apply_offset(r: Renderer, s: Stroke, off: dict) -> Stroke:
    """An artist's stroke-view edit, in the rest space: move (dx, dy proportions), turn (da rad,
    + = clockwise on screen) and scale about the stroke's centre."""
    P = stroke_points(r, s)
    c = P.mean(0)
    th, k = float(off.get("da", 0.0)), float(off.get("scale", 1.0))
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])  # y down: + = clockwise
    Q = (P - c) @ R.T * k + c + to_m(r, [[off.get("dx", 0.0), off.get("dy", 0.0)]])[0]
    return place_similar(r, s, P, Q)
