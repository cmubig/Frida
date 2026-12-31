"""How long does the FRIDA stroke model take to paint a frame? (no gradients)

Answers whether Paint Preview could stay on during editing.

Run from src/:

    python -m inbetween.bench_render
    python -m inbetween.bench_render --device cuda
    python -m inbetween.bench_render --device cpu
    python -m inbetween.bench_render --heights 256,384,768 --strokes 1,5,20,50
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import statistics
import time

import torch
from PIL import Image

from .render import Renderer
from .strokes import Stroke, sequence_from_dict, stroke_tensors


def _pick_device(want: str) -> str:
    if want == "cpu":
        return "cpu"
    if want == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
        return "cuda"
    # auto
    return "cuda" if torch.cuda.is_available() else "cpu"


def _clone_n(pool: list[Stroke], n: int) -> list[Stroke]:
    out = []
    for i in range(n):
        d = pool[i % len(pool)].to_dict()
        d["id"] = f"b{i}"
        d["order"] = i
        d["xt"] = float(max(0.05, min(0.95, d["xt"] + (i % 7) * 0.02)))
        d["yt"] = float(max(0.05, min(0.95, d["yt"] + (i % 5) * 0.03)))
        out.append(Stroke.from_dict(d))
    return out


def _median_ms(fn, reps: int, warmup: int) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return statistics.median(times), times[0], times[-1]


def _png_b64_ms(img: torch.Tensor) -> float:
    t0 = time.perf_counter()
    arr = (img.detach().float().cpu().numpy() * 255).astype("uint8")
    im = Image.fromarray(arr)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    _ = base64.b64encode(buf.getvalue())
    return (time.perf_counter() - t0) * 1000


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", default="caches/vae_sharpie_final")
    p.add_argument("--example", default="inbetween/examples/bend.json",
                   help="Keyframe JSON whose strokes are cloned for the bench")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--heights", default="256,384,768",
                   help="Comma-separated render heights (editor preview uses up to 768)")
    p.add_argument("--strokes", default="1,5,20,50",
                   help="Comma-separated stroke counts per frame")
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--batches", default="1,4,8",
                   help="Also microbench render_params batch sizes at height 256")
    args = p.parse_args(argv)

    device = _pick_device(args.device)
    heights = [int(x) for x in args.heights.split(",") if x.strip()]
    counts = [int(x) for x in args.strokes.split(",") if x.strip()]
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    torch.set_grad_enabled(False)

    print(f"torch {torch.__version__}  device={device}  "
          f"cuda_available={torch.cuda.is_available()}  "
          f"grad_enabled={torch.is_grad_enabled()}")
    if device == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"threads={torch.get_num_threads()}  cpus={os.cpu_count()}")
    print(f"cache={args.cache_dir}")

    with open(args.example) as f:
        seq = sequence_from_dict(json.load(f))
    pool = list(seq.keys[0].strokes.values())
    print(f"stroke pool from {args.example}: {len(pool)} ({', '.join(s.id for s in pool)})")
    print()

    hdr = f"{'size':>11} {'n':>4} {'med_ms':>8} {'min':>8} {'max':>8} {'fps':>7} {'png64_ms':>9} {'total':>8}"
    print(hdr)
    print("-" * len(hdr))

    for h in heights:
        t0 = time.perf_counter()
        r = Renderer(args.cache_dir, render_height=h, response="model", device=device)
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"# {r.H}x{r.W}  calibrated={r.calibrated}  load={load_ms:.0f}ms")
        for n in counts:
            strokes = _clone_n(pool, n)
            img_box = [None]

            def render():
                img_box[0] = r.render_frame(strokes)

            med, mn, mx = _median_ms(render, args.reps, args.warmup)
            enc = _png_b64_ms(img_box[0])
            print(f"{r.H:4d}x{r.W:<6d} {n:4d} {med:8.1f} {mn:8.1f} {mx:8.1f} "
                  f"{1000 / med:7.1f} {enc:9.1f} {med + enc:8.1f}")
        print()

    # Microbench: raw model forward cost (no compositing / PNG)
    print(f"# render_params batch microbench @ height=256 on {device}")
    r = Renderer(args.cache_dir, render_height=256, response="model", device=device)
    for b in batches:
        tens = [stroke_tensors(s, device) for s in _clone_n(pool, b)]

        def fwd():
            with torch.no_grad():
                r.render_params(tens)

        med, mn, mx = _median_ms(fwd, max(args.reps, 12), args.warmup)
        print(f"  batch={b}: med={med:.2f}ms  per_stroke={med / b:.2f}ms  "
              f"(min={mn:.2f} max={mx:.2f})")

    print()
    print("Reading the table:")
    print("  med_ms / fps  = render_frame only (what the model costs)")
    print("  png64_ms      = PNG + base64 (legacy /api/render format=png)")
    print("  total         = both; the editor FRIDA panel uses format=rgb instead (no PNG)")
    print("Rule of thumb: ~16ms ≈ 60fps interactive; ~33ms ≈ 30fps; >100ms feels laggy while dragging.")


if __name__ == "__main__":
    main()
