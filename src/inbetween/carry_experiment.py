"""Compare ways of turning generated in-betweens into painted strokes.

Synthetic shot (until real keys + ToonCrafter frames exist): a painted ball arcs over a
painted, static background. Keys are clean stroke sets; the "generated" in-betweens have the
right motion but brushwork that is re-sampled every frame (per-stroke jitter in position,
angle and color, plus slight blur), the way a video model re-invents texture each frame.

    python -m inbetween.carry_experiment --out ../outputs/carry
    python -m inbetween.carry_experiment --out /tmp/smoke --T 4 --iters 5 --iters_fresh 5   # quick

Outputs: <out>/metrics.csv, <out>/compare.gif, <out>/<method>/strokes.json + frames.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time

import cv2
import numpy as np
import torch

from .carry import (METHODS, Shot, fit_pose, layer_flicker, from_uint8, load_strokes, mse, render_strokes,
                    run_method, save_strokes, to_uint8)
from .render import Renderer
from .strokes import Stroke, stroke_tensors

TEMPLATE = [[0.0, 0.0], [0.004, 0.0004], [0.008, 0.0], [0.012, 0.0004]]


def make_stroke(i, xt, yt, a, color, length=1.0, z=0.6, prefix="s"):
    v = [[x * length, y * length] for x, y in TEMPLATE]
    return Stroke(id=f"{prefix}{i}", vertices=v, kappa=[0.5, 0.5], z=[z] * 4, xt=xt, yt=yt, a=a,
                  order=i, color=list(color))


def make_background(rng):
    out = []
    for i in range(34):  # sky: long horizontal strokes, light blues
        c = np.clip(np.array([0.62, 0.78, 0.92]) + rng.normal(0, 0.04, 3), 0, 1)
        out.append(make_stroke(i, rng.uniform(0.0, 0.85), rng.uniform(0.02, 0.6), rng.normal(0, 0.08), c,
                               length=3.0, z=0.85, prefix="bg"))
    for i in range(34, 60):  # ground: greens
        c = np.clip(np.array([0.45, 0.65, 0.35]) + rng.normal(0, 0.05, 3), 0, 1)
        out.append(make_stroke(i, rng.uniform(0.0, 0.85), rng.uniform(0.68, 0.98), rng.normal(0, 0.15), c,
                               length=3.0, z=0.85, prefix="bg"))
    return out


def center_on(r, s, y, x):
    """Shift a stroke so the middle of its path sits at (y, x) proportions."""
    with torch.no_grad():
        c = r.path_canvas(stroke_tensors(s)).mean(0)
    s.yt += y - float(c[0])
    s.xt += x - float(c[1])
    return s


def make_ball(r, center, radius, rng):
    """Filled ball: strokes following three rings plus the middle, orange/red shades
    (lighter toward the top-left, like a lit ball)."""
    cy, cx = center
    aspect = r.W / r.H
    out = []
    k = 0
    for ring_r, n in ((radius, 10), (radius * 0.62, 7), (radius * 0.28, 4)):
        for j in range(n):
            th = 2 * math.pi * j / n + rng.uniform(-0.12, 0.12)
            y, x = cy + ring_r * math.sin(th), cx + ring_r * math.cos(th) / aspect
            light = 0.5 - 0.5 * math.sin(th + math.pi / 4) * ring_r / radius
            c = np.clip(np.array([0.85, 0.32, 0.12]) + light * np.array([0.12, 0.35, 0.15])
                        + rng.normal(0, 0.04, 3), 0, 1)
            st = make_stroke(k, 0, 0, -th - math.pi / 2, c, length=0.7 + 0.3 * ring_r / radius, z=0.75)
            out.append(center_on(r, st, y, x))
            k += 1
    return out


def ball_center(u):
    return (0.72 - 0.42 * math.sin(math.pi * u), 0.18 + 0.6 * u)  # (y, x) canvas proportions


def ease(u):
    return u * u * (3 - 2 * u)


def move_strokes(r, strokes, c0, c1, theta):
    """Rigidly rotate strokes by theta about c0 and move c0 to c1 (proportions (y, x))."""
    c0m = r.to_metric(torch.tensor(c0))
    c1m = r.to_metric(torch.tensor(c1))
    R = torch.tensor([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    out = []
    for s in strokes:
        with torch.no_grad():
            yx = r.to_metric(r.path_canvas(stroke_tensors(s)))
        moved = (yx - c0m) @ R.T + c1m
        out.append(fit_pose(r, s, r.from_metric(moved)))
    return out


def jitter(strokes, rng, pos=0.006, ang=0.3, col=0.06):
    out = []
    for s in strokes:
        n = s.copy()
        n.xt += rng.normal(0, pos)
        n.yt += rng.normal(0, pos)
        n.a += rng.normal(0, ang)
        n.color = np.clip(np.array(s.color) + rng.normal(0, col, 3), 0, 1).tolist()
        out.append(n)
    return out


def synthetic_shot(r, T, seed=0):
    rng = np.random.default_rng(seed)
    bg = render_strokes(r, make_background(rng), torch.ones(3, r.H, r.W))
    c0 = ball_center(0.0)
    key_a = make_ball(r, c0, 0.11, rng)
    clean_strokes = []
    for t in range(T + 1):
        u = ease(t / T)
        clean_strokes.append(key_a if t == 0 else move_strokes(r, key_a, c0, ball_center(u), u * math.pi / 2))
    clean = [to_uint8(render_strokes(r, s, bg)) for s in clean_strokes]
    generated = []
    for t in range(1, T):
        img = to_uint8(render_strokes(r, jitter(clean_strokes[t], rng), bg))
        generated.append(cv2.GaussianBlur(img, (0, 0), 0.6))
    H, W = r.H, r.W
    true_motion = []
    for t in range(1, T + 1):  # exact layer motion from the strokes' known paths
        pts = []
        for strokes in (clean_strokes[t - 1], clean_strokes[t]):
            with torch.no_grad():
                yx = torch.cat([r.path_canvas(stroke_tensors(s)) for s in strokes])
            pts.append(np.stack([yx[:, 1].numpy() * W, yx[:, 0].numpy() * H], -1).astype(np.float32))
        true_motion.append(cv2.estimateAffinePartial2D(pts[0], pts[1])[0].astype(np.float32))
    return Shot(key_a=key_a, key_b=clean_strokes[T], bg=bg, generated=generated, clean=clean, T=T,
                true_motion=true_motion)


def label(img, text, scale=3):
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    bar = np.full((22, big.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, big], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="caches/vae_brush_final")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--T", type=int, default=12)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--iters_fresh", type=int, default=120)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--reuse", action="store_true", help="reuse methods already saved in --out")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(args.out, exist_ok=True)
    r = Renderer(args.cache, render_height=args.height)
    shot = synthetic_shot(r, args.T)
    key_b_img = to_uint8(render_strokes(r, shot.key_b, shot.bg))
    bg_np = to_uint8(shot.bg)

    seqs = {"clean (truth)": shot.clean, "generated": [shot.clean[0]] + shot.generated + [shot.clean[-1]]}
    rows = []
    for name, seq in seqs.items():
        rows.append(dict(method=name, flicker=layer_flicker(seq, shot.true_motion, shot.bg),
                         err_vs_truth=np.mean([mse(a, b) for a, b in zip(seq[1:-1], shot.clean[1:-1])]),
                         err_vs_generated=np.mean([mse(a, b) for a, b in zip(seq[1:-1], shot.generated)]),
                         pop_at_key_b=mse(seq[-2], key_b_img), sec_per_frame=float("nan")))
    for m in args.methods.split(","):
        t0 = time.time()
        fn = os.path.join(args.out, m, "strokes.json")
        if args.reuse and os.path.exists(fn):
            frames, times = load_strokes(fn)
        else:
            frames, times = run_method(r, shot, m, args.iters, args.iters_fresh)
        times = times or [float("nan")]
        imgs = [to_uint8(render_strokes(r, f, shot.bg)) for f in frames]
        seq = [shot.clean[0]] + imgs + [key_b_img]
        seqs[m] = seq
        os.makedirs(os.path.join(args.out, m), exist_ok=True)
        save_strokes(fn, frames, times)
        for i, im in enumerate(seq):
            cv2.imwrite(os.path.join(args.out, m, f"{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        rows.append(dict(method=m, flicker=layer_flicker(seq, shot.true_motion, shot.bg),
                         err_vs_truth=np.mean([mse(a, b) for a, b in zip(imgs, shot.clean[1:-1])]),
                         err_vs_generated=np.mean([mse(a, b) for a, b in zip(imgs, shot.generated)]),
                         pop_at_key_b=mse(imgs[-1], key_b_img), sec_per_frame=float(np.mean(times))))
        print(f"{m}: {time.time() - t0:.0f}s", rows[-1], flush=True)

    with open(os.path.join(args.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    import imageio.v2 as imageio
    names = list(seqs)
    gif = []
    for t in range(args.T + 1):
        gif.append(np.concatenate([label(seqs[n][t], n) for n in names], 1))
    imageio.mimsave(os.path.join(args.out, "compare.gif"), gif, duration=1 / 6, loop=0)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
