"""Carrying strokes through generated in-betweens (inbetween/carry.py)."""

import json
import math
import os

import cv2
import numpy as np
import pytest
import torch

from inbetween.carry import (advect_layer, fit_pose, layer_motion, load_shot, render_strokes, run_method,
                             to_uint8)
from inbetween.carry_experiment import make_stroke, synthetic_shot
from inbetween.render import Renderer
from inbetween.strokes import stroke_tensors

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "caches", "vae_brush_final")


@pytest.fixture(scope="module")
def r():
    return Renderer(CACHE, render_height=48)


def test_fit_pose_large_rigid_move(r):
    """The pose fit reaches far targets (a whole-canvas move plus a turn), not just small steps."""
    s = make_stroke(0, 0.2, 0.7, 0.3, [0, 0, 0])
    with torch.no_grad():
        yx = r.to_metric(r.path_canvas(stroke_tensors(s)))
    th = 1.2
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    c = yx.mean(0)
    tgt = r.from_metric((yx - c) @ R.T + c + torch.tensor([-0.08, 0.12]))
    got = r.path_canvas(stroke_tensors(fit_pose(r, s, tgt)))
    err_mm = (r.to_metric(got) - r.to_metric(tgt)).norm(dim=-1).max() * 1000
    assert err_mm < 0.5


def test_layer_motion_recovers_shift(r):
    """A pure shift of the moving layer is recovered from flow, and strokes follow it."""
    H, W = r.H, r.W
    flow = np.zeros((H, W, 2), np.float32)
    flow[..., 0], flow[..., 1] = 3.0, -2.0
    mask = np.zeros((H, W), bool)
    mask[10:30, 10:30] = True
    M = layer_motion(flow, mask)
    assert np.allclose(M, [[1, 0, 3], [0, 1, -2]], atol=1e-3)
    s = make_stroke(0, 0.4, 0.5, 0.0, [0, 0, 0])
    moved = advect_layer(r, [s], M, H, W)[0]
    d = (r.path_canvas(stroke_tensors(moved)) - r.path_canvas(stroke_tensors(s))).mean(0)
    assert float(d[1]) * W == pytest.approx(3.0, abs=0.05) and float(d[0]) * H == pytest.approx(-2.0, abs=0.05)


def test_shot_folder_round_trip(r, tmp_path):
    """A shot folder (keys.json + background.png + generated/) loads and runs every method;
    carried strokes keep their ids (correspondence by construction)."""
    shot = synthetic_shot(r, 3)
    doc = {"format": "frida-inbetween", "version": 3, "edits": [], "timing": {},
           "keys": [{"frame": 0, "strokes": [s.to_dict() for s in shot.key_a]},
                    {"frame": 3, "strokes": [s.to_dict() for s in shot.key_b]}]}
    (tmp_path / "keys.json").write_text(json.dumps(doc))
    cv2.imwrite(str(tmp_path / "background.png"), cv2.cvtColor(to_uint8(shot.bg), cv2.COLOR_RGB2BGR))
    os.makedirs(tmp_path / "generated")
    for i, g in enumerate(shot.generated):
        cv2.imwrite(str(tmp_path / "generated" / f"{i:03d}.png"), cv2.cvtColor(g, cv2.COLOR_RGB2BGR))
    loaded = load_shot(r, str(tmp_path))
    assert loaded.T == 3 and len(loaded.generated) == 2
    for m in ("perframe", "identity", "carry_nocoh", "carry"):
        frames, times = run_method(r, loaded, m, iters=1, iters_fresh=1)
        assert len(frames) == 2 and len(times) == 2
        if m != "perframe":
            assert [s.id for s in frames[-1]] == [s.id for s in loaded.key_a]
    os.remove(tmp_path / "generated" / "000.png")
    with pytest.raises(ValueError, match="need 2"):
        load_shot(r, str(tmp_path))
