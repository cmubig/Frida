"""Carry painted strokes through generated in-betweens.

Problem (one shot, one moving layer over a static painted background):

    inputs   key A strokes (frame 0), key B strokes (frame T), background strokes,
             generated raster in-betweens G_1..G_{T-1} (e.g. ToonCrafter output),
             optional motion (else registered from the generated frames)
    output   stroke sets S_1..S_{T-1}: renderable with FRIDA's stroke model,
             editable, and with stroke i in frame t the same stroke i in t+1

Method "carry" (ours), frame by frame from key A:
    1. motion   the moving layer's rigid motion from G_{t-1} to G_t, by registering the
                layer (difference from the background): template match, then ECC.
                Per-pixel optical flow fails on sparse painted texture.
    2. advect   move every stroke of S_{t-1} by that motion (same ids: correspondence)
    3. refine   a few steps of Adam on the stroke parameters to minimize
                  appearance  |render(S_t) - G_t|^2
                + temporal    |render(S_t) - moved render(S_{t-1})|^2
                + anchor      |params(S_t) - params(advected)|^2

Baselines (same renderer, same target frames):
    perframe      fresh strokes every frame, initialized from the target
                  (what FRIDA does when each frame is painted on its own)
    identity      carry strokes without moving them (the keyframing branch's
                  identity propagation), then refine
    carry_nocoh   ours without the temporal and anchor terms
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .render import Renderer
from .strokes import Stroke, stroke_from_tensors, stroke_tensors

PARAM_KEYS = ("vertices", "radii", "z", "xt", "yt", "a")
LR = {"vertices": 4e-4, "radii": 0.05, "z": 0.02, "xt": 2e-3, "yt": 2e-3, "a": 0.02, "color": 0.02}
# scale of each parameter group for the anchor term (one "unit" of change)
ANCHOR_SCALE = {"vertices": 2e-3, "radii": 0.5, "z": 0.2, "xt": 5e-3, "yt": 5e-3, "a": 0.1, "color": 0.1}


# ----------------------------------------------------------------- rendering ---
def composite(r: Renderer, params: List[dict], colors: List[torch.Tensor], bg: torch.Tensor) -> torch.Tensor:
    """Differentiable: strokes over a (3,H,W) background in list order -> (3,H,W)."""
    canvas = bg
    if not params:
        return canvas
    maps = r.render_params(params)
    for m, c in zip(maps, colors):
        canvas = canvas * (1 - m) + m * c.clamp(0, 1)[:, None, None]
    return canvas


def render_strokes(r: Renderer, strokes: List[Stroke], bg: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return composite(r, [stroke_tensors(s) for s in strokes],
                         [torch.tensor(s.color) for s in strokes], bg)


def to_uint8(img: torch.Tensor) -> np.ndarray:
    """(3,H,W) 0..1 -> (H,W,3) uint8."""
    return (img.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def from_uint8(img: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img.astype(np.float32) / 255).permute(2, 0, 1)


# -------------------------------------------------------------------- motion ---
def estimate_flow(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """Dense flow (H,W,2) in pixels (dx, dy) such that cur(p) ~ prev(p - flow).
    Computed backward-friendly: returns forward flow from prev to cur."""
    g0 = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(cur, cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(g0, g1, None, pyr_scale=0.5, levels=4, winsize=15,
                                        iterations=5, poly_n=5, poly_sigma=1.1, flags=0)


# ------------------------------------------------------------------ advection ---
def fit_pose(r: Renderer, s: Stroke, target_yx: torch.Tensor, iters: int = 40) -> Stroke:
    """Find xt, yt, a so the stroke's path (canvas proportions, (y, x)) lands on target_yx.
    Shape is unchanged: this is a rigid move. Starts from the closed-form best rotation
    (Procrustes; FRIDA's `a` turns counterclockwise with y up) and shift, then polishes."""
    p = stroke_tensors(s)
    tgt = r.to_metric(target_yx)
    with torch.no_grad():
        cur = r.to_metric(r.path_canvas(p))
        c, t = cur - cur.mean(0), tgt - tgt.mean(0)
        X0, Y0, X1, Y1 = c[:, 1], -c[:, 0], t[:, 1], -t[:, 0]
        phi = torch.atan2((X0 * Y1 - Y0 * X1).sum(), (X0 * X1 + Y0 * Y1).sum())
        p["a"] = p["a"] + phi
        shift = target_yx.mean(0) - r.path_canvas(p).mean(0)
        p["yt"] = p["yt"] + shift[0]
        p["xt"] = p["xt"] + shift[1]
    pose = {k: p[k].clone().requires_grad_(True) for k in ("xt", "yt", "a")}
    opt = torch.optim.Adam(pose.values(), lr=5e-4)
    for i in range(iters):
        opt.zero_grad()
        cur = r.to_metric(r.path_canvas(p, pose["xt"], pose["yt"], pose["a"]))
        loss = ((cur - tgt) ** 2).sum(-1).mean()
        loss.backward()
        opt.step()
    p.update({k: v.detach() for k, v in pose.items()})
    out = stroke_from_tensors(s, p)
    out.color = list(s.color)
    return out


def layer_motion(flow: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
    """One similarity transform (2x3, pixels) for the whole moving layer: RANSAC fit of
    p -> p + flow(p) over the layer's pixels. Per-pixel flow on generated frames is noisy
    (brushwork changes every frame); the layer as a whole moves coherently."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        return None
    src = np.stack([xs, ys], -1).astype(np.float32)
    dst = src + flow[ys, xs]
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    return M


def layer_image(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """How much each pixel differs from the static background (float32, the moving layer only)."""
    return np.abs(img.astype(np.float32) - bg.astype(np.float32)).sum(-1) / (3 * 255)


def register_layer(prev: np.ndarray, cur: np.ndarray, bg: np.ndarray) -> Optional[np.ndarray]:
    """Rigid motion (2x3, pixels) of the moving layer from prev to cur, by registering the
    layer images directly: template matching for the shift (handles large moves), then ECC
    for rotation. Sparse painted texture defeats optical flow; the layer as a whole does not."""
    L0, L1 = layer_image(prev, bg), layer_image(cur, bg)
    m = L0 > 40 / 255
    if m.sum() < 6:
        return None
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tpl = L0[y0:y1, x0:x1]
    H, W = L0.shape
    pad = max(H, W)
    big = cv2.copyMakeBorder(L1, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    res = cv2.matchTemplate(big, tpl, cv2.TM_CCORR_NORMED)
    _, _, _, (bx, by) = cv2.minMaxLoc(res)
    dx, dy = bx - pad - x0, by - pad - y0
    M = np.array([[1, 0, dx], [0, 1, dy]], np.float32)
    a, b = cv2.GaussianBlur(L0, (0, 0), 1.5), cv2.GaussianBlur(L1, (0, 0), 1.5)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    # ECC returns W with cur(W(x)) ~ prev(x): already prev -> cur. Keep a rotation only if
    # it clearly aligns better than the shift alone (round shapes hide their rotation).
    best, best_cc = M, -1.0
    for mode in (cv2.MOTION_TRANSLATION, cv2.MOTION_EUCLIDEAN):
        try:
            cc, W_ = cv2.findTransformECC(a, b, M.copy(), mode, crit, None, 5)
        except cv2.error:
            continue
        if mode == cv2.MOTION_TRANSLATION or cc > best_cc + 0.01:
            best, best_cc = W_, cc
    M = best
    return M.astype(np.float32)


def layer_mask(img: np.ndarray, bg: np.ndarray, thresh: int = 40) -> np.ndarray:
    """Pixels where the frame differs from the static background (the moving layer)."""
    return np.abs(img.astype(np.int32) - bg.astype(np.int32)).sum(-1) > thresh


def warp_layer(img: torch.Tensor, mask: np.ndarray, bg: torch.Tensor, M: np.ndarray) -> torch.Tensor:
    """Previous frame with only its moving layer moved by M, over the static background:
    what the current frame should look like if nothing but the motion changed."""
    H, W = mask.shape
    lay = cv2.warpAffine(img.permute(1, 2, 0).numpy(), M.astype(np.float32), (W, H), flags=cv2.INTER_LINEAR)
    m = cv2.warpAffine(mask.astype(np.float32), M.astype(np.float32), (W, H), flags=cv2.INTER_LINEAR)
    m = torch.from_numpy(m)[None].clamp(0, 1)
    return torch.from_numpy(lay).permute(2, 0, 1) * m + bg * (1 - m)


def advect_layer(r: Renderer, strokes: List[Stroke], M: np.ndarray, H: int, W: int) -> List[Stroke]:
    """Move every stroke of the layer by the same pixel-space similarity M."""
    out = []
    for s in strokes:
        with torch.no_grad():
            yx = r.path_canvas(stroke_tensors(s))
        px = np.stack([yx[:, 1].numpy() * W, yx[:, 0].numpy() * H], -1)
        q = px @ M[:, :2].T + M[:, 2]
        out.append(fit_pose(r, s, torch.from_numpy(np.stack([q[:, 1] / H, q[:, 0] / W], -1)).float()))
    return out


# ----------------------------------------------------------------- refinement ---
@dataclass
class RefineWeights:
    appearance: float = 1.0
    temporal: float = 0.0
    anchor: float = 0.0


def refine(r: Renderer, init: List[Stroke], target: torch.Tensor, bg: torch.Tensor, iters: int,
           w: RefineWeights, prev_warped: Optional[torch.Tensor] = None) -> List[Stroke]:
    p = [stroke_tensors(s) for s in init]
    for d in p:
        for k in PARAM_KEYS:
            d[k] = d[k].clone().requires_grad_(True)
    colors = [torch.tensor(s.color, requires_grad=True) for s in init]
    anchors = [{k: d[k].detach().clone() for k in PARAM_KEYS} for d in p]
    anchor_cols = [c.detach().clone() for c in colors]
    groups = [{"params": [d[k] for d in p], "lr": LR[k]} for k in PARAM_KEYS]
    groups.append({"params": colors, "lr": LR["color"]})
    opt = torch.optim.Adam(groups)
    for _ in range(iters):
        opt.zero_grad()
        img = composite(r, p, colors, bg)
        loss = w.appearance * ((img - target) ** 2).mean()
        if w.temporal and prev_warped is not None:
            loss = loss + w.temporal * ((img - prev_warped) ** 2).mean()
        if w.anchor:
            reg = 0.0
            for d, a in zip(p, anchors):
                for k in PARAM_KEYS:
                    reg = reg + (((d[k] - a[k]) / ANCHOR_SCALE[k]) ** 2).mean()
            for c, a in zip(colors, anchor_cols):
                reg = reg + (((c - a) / ANCHOR_SCALE["color"]) ** 2).mean()
            loss = loss + w.anchor * reg / len(p)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for d in p:
                d["z"].clamp_(0.1, 0.95)
    out = []
    for s, d, c in zip(init, p, colors):
        n = stroke_from_tensors(s, {k: d[k].detach() for k in PARAM_KEYS})
        n.color = c.detach().clamp(0, 1).tolist()
        out.append(n)
    return out


def init_from_target(r: Renderer, target: np.ndarray, bg: np.ndarray, n: int, template: Stroke,
                     rng: np.random.Generator) -> List[Stroke]:
    """Fresh strokes for one frame: placed where the target differs from the background,
    colored from the target (FRIDA-style smart init)."""
    H, W = target.shape[:2]
    diff = np.abs(target.astype(np.float32) - bg.astype(np.float32)).sum(-1)
    w = (diff > 30).astype(np.float64).ravel() + 1e-6
    idx = rng.choice(H * W, size=n, p=w / w.sum())
    out = []
    for i, k in enumerate(idx):
        y, x = divmod(int(k), W)
        s = template.copy()
        s.id = f"f{i}"
        s.xt, s.yt = (x + 0.5) / W, (y + 0.5) / H
        s.a = float(rng.uniform(-math.pi, math.pi))
        s.color = (target[y, x] / 255.0).tolist()
        out.append(s)
    return out


# -------------------------------------------------------------------- methods ---
@dataclass
class Shot:
    key_a: List[Stroke]
    key_b: List[Stroke]
    bg: torch.Tensor                      # (3,H,W) rendered background
    generated: List[np.ndarray]           # in-betweens only, frames 1..T-1, (H,W,3) uint8
    clean: Optional[List[np.ndarray]] = None  # synthetic ground truth for frames 0..T (optional)
    true_motion: Optional[List[np.ndarray]] = None  # synthetic: layer motion t-1 -> t, t = 1..T
    T: int = 0


METHODS = ("perframe", "identity", "carry_nocoh", "carry")


def run_method(r: Renderer, shot: Shot, method: str, iters: int, iters_fresh: int,
               w_temporal: float = 1.0, w_anchor: float = 0.02, seed: int = 0) -> Tuple[List[List[Stroke]], List[float]]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    frames_in = [to_uint8(render_strokes(r, shot.key_a, shot.bg))] + shot.generated
    bg_np = to_uint8(shot.bg)
    out, times = [], []
    prev = shot.key_a
    prev_img = render_strokes(r, prev, shot.bg)
    for t in range(1, shot.T):
        t0 = time.time()
        target = from_uint8(shot.generated[t - 1])
        if method == "perframe":
            init = init_from_target(r, shot.generated[t - 1], bg_np, len(shot.key_a), shot.key_a[0], rng)
            cur = refine(r, init, target, shot.bg, iters_fresh, RefineWeights())
        elif method == "identity":
            cur = refine(r, prev, target, shot.bg, iters, RefineWeights())
        else:
            H, W = bg_np.shape[:2]
            M = register_layer(frames_in[t - 1], frames_in[t], bg_np)
            if M is None:
                M = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
            moved = advect_layer(r, prev, M, H, W)
            if method == "carry_nocoh":
                cur = refine(r, moved, target, shot.bg, iters, RefineWeights())
            else:
                warped = warp_layer(prev_img, layer_mask(to_uint8(prev_img), bg_np), shot.bg, M)
                cur = refine(r, moved, target, shot.bg, iters,
                             RefineWeights(temporal=w_temporal, anchor=w_anchor), prev_warped=warped)
        times.append(time.time() - t0)
        out.append(cur)
        prev, prev_img = cur, render_strokes(r, cur, shot.bg)
    return out, times


# -------------------------------------------------------------------- metrics ---
def reference_motion(ref: List[np.ndarray], bg: np.ndarray) -> List[np.ndarray]:
    """Layer motion between consecutive reference frames (e.g. the generated in-betweens)."""
    out = []
    for t in range(1, len(ref)):
        M = register_layer(ref[t - 1], ref[t], bg)
        out.append(np.array([[1, 0, 0], [0, 1, 0]], np.float32) if M is None else M)
    return out


def layer_flicker(frames: List[np.ndarray], motion: List[np.ndarray], bg: torch.Tensor) -> float:
    """Flicker x1000: mean squared difference between each frame and the previous frame with
    its moving layer moved by the reference motion, over the pixels either one covers.
    A sequence that only moves as the motion says scores ~0; reshuffled brushwork scores high."""
    bg_np = to_uint8(bg)
    errs = []
    for t in range(1, len(frames)):
        prev = from_uint8(frames[t - 1])
        m_prev = layer_mask(frames[t - 1], bg_np)
        pred = warp_layer(prev, m_prev, bg, motion[t - 1])
        region = layer_mask(frames[t], bg_np) | (layer_mask(to_uint8(pred), bg_np))
        e = ((from_uint8(frames[t]) - pred) ** 2).mean(0).numpy()
        errs.append(float(e[region].mean()) if region.any() else 0.0)
    return 1000 * float(np.mean(errs))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared difference x1000 between two (H,W,3) uint8 images."""
    d = (a.astype(np.float32) - b.astype(np.float32)) / 255
    return 1000 * float((d ** 2).mean())


def save_strokes(path: str, frames: List[List[Stroke]], times: Optional[List[float]] = None) -> None:
    with open(path, "w") as f:
        json.dump({"frames": [[s.to_dict() for s in fr] for fr in frames], "sec_per_frame": times}, f)


def load_strokes(path: str) -> Tuple[List[List[Stroke]], Optional[List[float]]]:
    with open(path) as f:
        d = json.load(f)
    if isinstance(d, list):
        d = {"frames": d, "sec_per_frame": None}
    return [[Stroke.from_dict(x) for x in fr] for fr in d["frames"]], d["sec_per_frame"]


# ---------------------------------------------------------------- real shots ---
def load_shot(r: Renderer, shot_dir: str) -> Shot:
    """A shot folder:

        keys.json       the editor's keyframe file; first key = A, last key = B
                        (strokes of the moving layer only)
        background.png  the static painted background (optional; white if absent)
        generated/      the video model's in-betweens, any image names, sorted;
                        one per frame strictly between the two keys

    Images are resized to the renderer's canvas."""
    import glob
    from .strokes import load_sequence
    seq = load_sequence(os.path.join(shot_dir, "keys.json"))
    ka, kb = seq.keys[0], seq.keys[-1]
    size = (r.W, r.H)
    bg_fn = os.path.join(shot_dir, "background.png")
    if os.path.exists(bg_fn):
        bg_img = cv2.cvtColor(cv2.imread(bg_fn), cv2.COLOR_BGR2RGB)
        bg = from_uint8(cv2.resize(bg_img, size, interpolation=cv2.INTER_AREA))
    else:
        bg = torch.ones(3, r.H, r.W)
    files = sorted(f for f in glob.glob(os.path.join(shot_dir, "generated", "*"))
                   if f.lower().endswith((".png", ".jpg", ".jpeg")))
    T = kb.frame - ka.frame
    if len(files) != T - 1:
        raise ValueError(f"{len(files)} generated frames, but keys at {ka.frame} and {kb.frame} "
                         f"need {T - 1}")
    gen = [cv2.resize(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB), size, interpolation=cv2.INTER_AREA)
           for f in files]
    return Shot(key_a=ka.ordered(), key_b=kb.ordered(), bg=bg, generated=gen, T=T)


def main():
    import argparse
    import csv
    ap = argparse.ArgumentParser(description="Carry painted strokes through generated in-betweens.")
    ap.add_argument("shot", help="shot folder (keys.json, background.png, generated/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="caches/vae_brush_final")
    ap.add_argument("--height", type=int, default=96)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--iters_fresh", type=int, default=120)
    ap.add_argument("--methods", default=",".join(METHODS))
    a = ap.parse_args()
    r = Renderer(a.cache, render_height=a.height)
    shot = load_shot(r, a.shot)
    os.makedirs(a.out, exist_ok=True)
    key_b_img = to_uint8(render_strokes(r, shot.key_b, shot.bg))
    key_a_img = to_uint8(render_strokes(r, shot.key_a, shot.bg))
    ref = [key_a_img] + shot.generated + [key_b_img]  # motion reference: the generated frames
    motion = reference_motion(ref, to_uint8(shot.bg))
    rows = [dict(method="generated", flicker=layer_flicker(ref, motion, shot.bg), err_vs_generated=0.0,
                 pop_at_key_b=mse(shot.generated[-1], key_b_img), sec_per_frame=float("nan"))]
    for m in a.methods.split(","):
        frames, times = run_method(r, shot, m, a.iters, a.iters_fresh)
        imgs = [to_uint8(render_strokes(r, f, shot.bg)) for f in frames]
        os.makedirs(os.path.join(a.out, m), exist_ok=True)
        save_strokes(os.path.join(a.out, m, "strokes.json"), frames, times)
        for i, im in enumerate([key_a_img] + imgs + [key_b_img]):
            cv2.imwrite(os.path.join(a.out, m, f"{i:03d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        rows.append(dict(method=m, flicker=layer_flicker([key_a_img] + imgs + [key_b_img], motion, shot.bg),
                         err_vs_generated=float(np.mean([mse(x, g) for x, g in zip(imgs, shot.generated)])),
                         pop_at_key_b=mse(imgs[-1], key_b_img), sec_per_frame=float(np.mean(times))))
        print(rows[-1], flush=True)
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
