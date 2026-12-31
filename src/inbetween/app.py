"""Local server for the in-betweening editor.

Run from src/:

    python -m inbetween.app                      # opens http://localhost:8765
    python -m inbetween.app --cache_dir caches/vae_brush_final --port 9000

The editor (inbetween/editor/) runs in the browser; this server gives it the
stroke model's calibration, fits freehand marks to robot strokes, generates
in-betweens with the pipeline and renders exact stroke-model previews. It
only listens on localhost and uses the Python standard library.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict

import torch

from .fit import fit_mark, fit_stroke, min_line_z, visible_z_min
from .interpolate import interpolate
from .metrics import popping
from .refine import RefineConfig, refine
from .render import RESPONSES, Renderer
from .strokes import Stroke, frames_from_dict, frames_to_dict, sequence_from_dict

EDITOR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "editor")
MAX_BODY = 20 * 1024 * 1024


@dataclass
class RawBody:
    """Binary HTTP response (distinct from zip downloads, which stay as bare bytes)."""
    data: bytes
    content_type: str = "application/octet-stream"
    headers: Dict[str, str] = field(default_factory=dict)


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_materials(ink: bool) -> str:
    """The materials JSON FRIDA would use for this setup, relative to src/."""
    for name in (["../materials_vae_sharpie.json", "../materials_ink.json"] if ink else
                 ["../materials_xarm_paint.json"]) + ["../materials.json"]:
        if os.path.exists(name):
            return name
    return "../materials.json"


class State:
    def __init__(self, cache_dir: str, response: str, ink: bool, materials_json: str = None,
                 device: str = None):
        self.cache_dir = cache_dir
        self.ink = ink
        self.materials_json = materials_json or default_materials(ink)
        self.device = device or default_device()
        self._frida_opt = None
        self.lock = threading.Lock()
        self.renderers = {}
        self.response = response
        self.bound_cache = {}  # shapes.Bound by (shape, its strokes): binding is computed once

    def renderer(self, response=None, height=256, device=None) -> Renderer:
        """Stroke-model renderer. Default device is the preview device (often CUDA).

        Fit / in-between / shapes use ``device="cpu"``: that path math still assumes
        CPU tensors (and some call sites call ``.numpy()``)."""
        dev = self.device if device is None else device
        key = (response or self.response, height, dev)
        if key not in self.renderers:
            self.renderers[key] = Renderer(
                self.cache_dir, render_height=height, response=key[0], device=dev)
        return self.renderers[key]

    def pipeline(self, response=None) -> Renderer:
        """CPU renderer for editing / in-betweening (not the FRIDA paint panel)."""
        return self.renderer(response, height=256, device="cpu")

    def frida_opt(self):
        """FRIDA Options for building plans (loaded on first use)."""
        if self._frida_opt is None:
            from .export_plans import frida_options
            if not os.path.exists(self.materials_json):
                raise FileNotFoundError(f"FRIDA materials file not found: {self.materials_json}. "
                                        "Restart the editor with --materials_json <file>.")
            self._frida_opt = frida_options(self.cache_dir, self.materials_json, self.ink)
        return self._frida_opt

    def config(self) -> dict:
        r = self.renderer()
        m = r.model
        return {
            "cache_dir": self.cache_dir,
            "calibrated": r.calibrated,
            "response": self.response,
            "responses": list(RESPONSES),
            "ink": self.ink,
            "device": self.device,
            "canvas_width_m": r.settings.CANVAS_WIDTH_M,
            "canvas_height_m": r.settings.CANVAS_HEIGHT_M,
            "min_stroke_z": r.settings.MIN_STROKE_Z,
            "max_stroke_length_m": r.settings.MAX_STROKE_LENGTH,
            "visible_z_min": visible_z_min(r),
            "line_z_min": min_line_z(r),
            "x_m": float(m.x_m), "y_m": float(m.y_m), "x_b": float(m.x_b), "y_b": float(m.y_b),
            "thick_mult": float(m.renderer.thick_mult), "thick_bias": float(m.renderer.thick_bias),
            "dark_exp": float(m.renderer.dark_exp),
        }


def make_handler(state: State):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=EDITOR_DIR, **kw)

        def log_message(self, fmt, *args):  # quieter console
            if self.path.startswith("/api/"):
                return
            super().log_message(fmt, *args)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/config":
                with state.lock:
                    return self._json(200, state.config())
            return super().do_GET()

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                return self._json(413, {"error": "request too large"})
            try:
                req = json.loads(self.rfile.read(n) or b"{}")
                # Long jobs (in-between / refine) keep the lock so a FRIDA preview
                # request cannot starve them; short routes still serialize briefly.
                with state.lock:
                    out = self.route(req)
                if out is None:
                    return self._json(404, {"error": "unknown endpoint"})
                if isinstance(out, RawBody):
                    self.send_response(200)
                    self.send_header("Content-Type", out.content_type)
                    self.send_header("Content-Length", str(len(out.data)))
                    for k, v in out.headers.items():
                        self.send_header(k, v)
                    self.end_headers()
                    return self.wfile.write(out.data)
                if isinstance(out, bytes):  # a file download (zip)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    return self.wfile.write(out)
                return self._json(200, out)
            except Exception as e:  # report errors to the editor instead of dropping the connection
                traceback.print_exc()
                return self._json(400, {"error": str(e)})

        def route(self, req):
            if self.path == "/api/fit":
                color = req.get("color", [0.05, 0.05, 0.05])
                r = state.pipeline()
                if req.get("split", True):
                    pieces = fit_mark(req["points"], req.get("pressure", []), r,
                                      max_err_mm=float(req.get("max_err_mm", 1.0)), color=color)
                else:
                    pieces = [fit_stroke(req["points"], req.get("pressure", []), r, color=color)]
                return {"strokes": [{"stroke": s.to_dict(), "error_mm": e} for s, e in pieces],
                        "stroke": pieces[0][0].to_dict(), "error_mm": max(e for _, e in pieces)}
            if self.path == "/api/inbetween":
                import time as _time
                seq = sequence_from_dict(req["doc"])
                # Prefer CUDA for refine (many soft-renders); fall back to CPU pipeline.
                r = state.renderer(req.get("response"), height=256, device=state.device)
                method = req.get("method", "refined")
                warnings = []
                t0 = _time.perf_counter()
                print(f"[inbetween] {method} on {r.device}: {len(seq.keys)} keys…", flush=True)
                frames = interpolate(seq, "linear" if method == "linear" else "arc", r, warnings)
                print(f"[inbetween] interpolate {_time.perf_counter() - t0:.1f}s", flush=True)
                if method == "refined":
                    # Lighter settings for the interactive editor (CLI keeps RefineConfig defaults).
                    cfg = RefineConfig(verbose=True, search_steps=21, iters=12)
                    t1 = _time.perf_counter()
                    frames, _ = refine(seq, frames, r, cfg, ink=state.ink)
                    print(f"[inbetween] refine {_time.perf_counter() - t1:.1f}s", flush=True)
                summary = popping(seq, frames, r)["summary_mean_over_strokes"]
                print(f"[inbetween] done {_time.perf_counter() - t0:.1f}s total", flush=True)
                return {**frames_to_dict(frames, {"method": method}), "metrics": summary, "warnings": warnings}
            if self.path == "/api/export_plans":
                from .export_plans import plans_zip
                frames = frames_from_dict(req["frames"])
                return plans_zip(frames, state.frida_opt(), json.dumps(req["frames"], indent=1))
            if self.path == "/api/shapes/convert":  # object view -> strokes attached to the shape
                from .shapes import Shape, convert
                shape = Shape.from_dict(req["shape"])
                b = convert(state.pipeline(), shape)
                for i, st in enumerate(b.strokes):
                    st.order = int(req.get("order", 0)) * 1000 + i
                return {"strokes": [st.to_dict() for st in b.strokes]}
            if self.path == "/api/shapes/frames":  # attached strokes placed on each frame
                from .shapes import Shape, convert, strokes_at
                r = state.pipeline()
                frames = {int(f): [] for f in req["frames"]}
                for d in req["shapes"]:
                    made = req.get("shape_strokes", {}).get(d["id"])
                    if not made:
                        continue
                    shape = Shape.from_dict(d)
                    offs = {st["id"]: req["offsets"][st["id"]] for st in made if st["id"] in req.get("offsets", {})}
                    rest = {k: d.get(k) for k in ("id", "kind", "bind", "shrink", "style")}  # what the binding depends on
                    if not d.get("bind"):
                        rest["first"] = d["keys"][min(d["keys"], key=int)]
                    key = json.dumps([rest, made, offs], sort_keys=True)
                    b = state.bound_cache.get(key)
                    if b is None:
                        b = convert(r, shape, [Stroke.from_dict(x) for x in made], offsets=offs)
                        state.bound_cache = {**dict(list(state.bound_cache.items())[-40:]), key: b}
                    b.shape = shape  # same binding, current keys
                    ks = sorted(shape.keys)
                    done = {}  # before its first key / after its last the shape holds: place once
                    for f in frames:
                        fe = min(max(f, ks[0]), ks[-1])
                        if fe not in done:
                            done[fe] = [st.to_dict() for st in strokes_at(r, b, fe, timing=req.get("timing", {}))]
                        frames[f] += done[fe]
                return {"frames": {str(f): v for f, v in frames.items()}}
            if self.path == "/api/interpret":  # markup -> motion units by a language model (notation.py)
                from .notation import interpret
                return interpret(req["image"], req.get("note", ""), req.get("model"))
            if self.path == "/api/render":
                height = int(req.get("height", 256))
                r = state.renderer(req.get("response"), height)
                strokes = [Stroke.from_dict(d) for d in req.get("strokes", [])]
                img = r.render_frame(strokes)
                fmt = (req.get("format") or "png").lower()
                if fmt == "rgb":
                    return _rgb_raw(img)
                return {"png": _png_b64(img), "width": r.W, "height": r.H}
            return None

    return Handler


def _rgb_raw(img: torch.Tensor) -> RawBody:
    """Contiguous uint8 RGB for the editor's FRIDA side panel (no PNG)."""
    arr = (img.detach().float().clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    return RawBody(
        data=arr.tobytes(order="C"),
        content_type="application/octet-stream",
        headers={"X-Width": str(w), "X-Height": str(h)},
    )


def _png_b64(img: torch.Tensor) -> str:
    from PIL import Image
    im = Image.fromarray((img.cpu().numpy() * 255).astype("uint8"))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir", default="caches/vae_sharpie_final")
    ap.add_argument("--response", choices=RESPONSES, default="model")
    ap.add_argument("--paint", action="store_true", help="paint setup instead of ink/marker")
    ap.add_argument("--materials_json", default=None,
                    help="FRIDA materials file for File > Export FRIDA Plans "
                         "(default: ../materials_vae_sharpie.json for ink, ../materials_xarm_paint.json for paint)")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="device for the stroke model (default: cuda if available)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no_browser", action="store_true")
    args = ap.parse_args(argv)

    if args.device == "auto":
        device = default_device()
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")
    else:
        device = args.device

    state = State(args.cache_dir, args.response, ink=not args.paint,
                  materials_json=args.materials_json, device=device)
    state.config()  # load the model once up front so errors show immediately
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    url = f"http://localhost:{args.port}/"
    print(f"[inbetween] editor running at {url}  (stroke model: {args.cache_dir}; device={device}; Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
