"""Demo: shapes animated in the object view, strokes following in the stroke view.

    python -m inbetween.shapes_demo --out ../outputs/shapes_demo [--style hatch] [--shrink drop]

A ball (filled ellipse) squashes and shrinks as it lands; a cloud (one continuous line)
stretches and drifts. Writes object_vs_stroke.gif (left: shapes with their points; right:
brush strokes), with one stroke of each shape drawn in blue on every frame to show it is
the same stroke throughout, and stats.txt (strokes per frame, seconds per frame).
"""

from __future__ import annotations

import argparse
import math
import os
import time

import cv2
import numpy as np

from .render import Renderer
from .shapes import Shape, convert, ellipse, strokes_at


def cloud(cx, cy, w, h, bumps=5, n_per=10, asp=1.0):
    """A cloud outline as one continuous pen path: bumps along the top, flatter bottom."""
    pts = []
    for i in range(bumps):  # top bumps, left to right
        a0 = cx - w / 2 + w * i / bumps
        for k in range(n_per):
            t = k / n_per
            x = a0 + w / bumps * t
            y = cy - h * 0.35 - h * 0.45 * math.sin(math.pi * t) * (0.7 + 0.3 * math.sin(i * 1.7))
            pts.append([x, y])
    for k in range(n_per * 2 + 1):  # bottom, right to left, gently curved
        t = k / (n_per * 2)
        pts.append([cx + w / 2 - w * t, cy + h * 0.25 + h * 0.08 * math.sin(math.pi * t)])
    return pts


def draw_shape(img, pts, H, W, color, closed, show_points=True):
    P = np.array([[x * W, y * H] for x, y in pts], np.int32)
    cv2.polylines(img, [P], closed, color, 1, cv2.LINE_AA)
    if show_points:
        for p in P:
            cv2.circle(img, tuple(int(v) for v in p), 2, color, -1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="caches/vae_brush_final")
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--style", default="hatch")
    ap.add_argument("--shrink", default="auto")
    ap.add_argument("--frames", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    r = Renderer(a.cache, render_height=a.height)
    asp = r.W / r.H
    T = a.frames
    ball = Shape("ball", "fill", {0: ellipse(0.2, 0.42, 0.13 / asp, 0.13),
                                  T: ellipse(0.62, 0.78, 0.15 / asp, 0.06)},
                 color=[0.9, 0.42, 0.12], style=a.style, shrink=a.shrink)
    sky = Shape("cloud", "line", {0: cloud(0.62, 0.25, 0.32, 0.16, asp=asp),
                                  T: cloud(0.72, 0.22, 0.42, 0.13, asp=asp)}, color=[0.15, 0.25, 0.55])
    t0 = time.time()
    bound = [convert(r, ball), convert(r, sky)]
    conv_s = time.time() - t0
    # one stroke per shape in blue: for a fill, one that is never dropped (early in the drop order)
    hl = {b.shape.id: (b.strokes[b.rank.index(1)].id if b.shape.kind == "fill" else b.strokes[len(b.strokes) // 2].id)
          for b in bound}

    frames, stats = [], []
    for f in range(T + 1):
        t1 = time.time()
        placed = []
        for b in bound:
            for s in strokes_at(r, b, f, ease=lambda t: t * t * (3 - 2 * t)):
                if s.id == hl[b.shape.id]:
                    s.color = [0.1, 0.35, 0.95]
                placed.append(s)
        dt = time.time() - t1
        img = np.ascontiguousarray((r.render_frame(placed).numpy() * 255).astype(np.uint8))
        obj = np.full_like(img, 255)
        draw_shape(obj, ball.at(f, lambda t: t * t * (3 - 2 * t)), r.H, r.W, (230, 110, 30), True)
        draw_shape(obj, sky.at(f, lambda t: t * t * (3 - 2 * t)), r.H, r.W, (40, 60, 140), False)
        for im, label in ((obj, f"object view  f{f + 1}"), (img, "stroke view")):
            cv2.putText(im, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        frames.append(np.concatenate([obj, np.full((r.H, 4, 3), 120, np.uint8), img], 1))
        n_ball = sum(1 for s in placed if s.id.startswith("ball."))
        stats.append((f, n_ball, len(placed) - n_ball, dt))
        print(f"frame {f}: ball {n_ball} strokes, cloud {len(placed) - n_ball}, {dt:.1f}s", flush=True)

    import imageio.v2 as imageio
    big = [cv2.resize(fr, None, fx=2, fy=2, interpolation=cv2.INTER_AREA) for fr in frames]
    imageio.mimsave(os.path.join(a.out, "object_vs_stroke.gif"), big + big[::-1], duration=1 / 8, loop=0)
    cv2.imwrite(os.path.join(a.out, "strip.png"),
                cv2.cvtColor(np.concatenate([frames[0], frames[T // 2], frames[T]], 0), cv2.COLOR_RGB2BGR))
    with open(os.path.join(a.out, "stats.txt"), "w") as fh:
        fh.write(f"style {a.style}, shrink mode {a.shrink}; convert to strokes {conv_s:.1f}s\n")
        fh.write("frame  ball_strokes  cloud_strokes  seconds\n")
        for f, nb, nc, dt in stats:
            fh.write(f"{f + 1:5d}  {nb:12d}  {nc:13d}  {dt:7.1f}\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
