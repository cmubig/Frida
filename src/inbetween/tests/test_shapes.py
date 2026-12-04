"""Shapes animated in the object view, with brush strokes attached (inbetween/shapes.py)."""

import os

import numpy as np
import pytest

from inbetween.render import Renderer
from inbetween.shapes import (Shape, convert, ellipse, line_at, line_param, mean_value_coords,
                              stroke_points, strokes_at)

CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "caches", "vae_brush_final")


@pytest.fixture(scope="module")
def r():
    return Renderer(CACHE, render_height=64)


def test_mean_value_coords_reproduce_points():
    P = np.array([[0, 0], [2, 0], [3, 1], [1.5, 2.5], [0, 2]], float)
    Q = np.array([[1, 1], [0.2, 0.3], [2.5, 1.0], [1.0, 2.2], [3.1, 1.05]])  # last: just outside
    W = mean_value_coords(P, Q)
    assert np.allclose(W.sum(1), 1) and np.allclose(W @ P, Q, atol=1e-9)
    # a shape moved and scaled: the same weights give the moved points
    assert np.allclose(W @ (P * 2 + 5), Q * 2 + 5, atol=1e-9)


def test_line_param_round_trip():
    L = np.array([[0, 0], [1, 0], [1, 1], [3, 1]], float)
    Q = np.array([[0.5, 0], [1, 0.25], [2, 1], [3, 1]])
    u = line_param(L, Q)
    assert np.allclose(u, [0.5, 1.25, 2.5, 3.0]) and np.allclose(line_at(L, u), Q)


def test_fill_follows_shape_shrink_vs_drop(r):
    """Hatching (auto = shrink) keeps every stroke on a squash; dabs (auto = drop) lose
    strokes in proportion to the area; strokes keep their ids; edits apply on every frame."""
    a = ellipse(0.3, 0.5, 0.1, 0.13, 16)
    b = [[0.65 + (x - 0.3) * 1.2, 0.7 + (y - 0.5) * 0.4] for x, y in a]  # moved, squashed: area x0.48
    hatch = convert(r, Shape("h", "fill", {0: a, 8: b}, style="hatch"))
    s0, s8 = strokes_at(r, hatch, 0), strokes_at(r, hatch, 8)
    assert [s.id for s in s0] == [s.id for s in s8] == [s.id for s in hatch.strokes]
    c0 = np.mean([stroke_points(r, s).mean(0) for s in s0], 0)
    c8 = np.mean([stroke_points(r, s).mean(0) for s in s8], 0)
    from inbetween.shapes import to_m
    shift = to_m(r, [[0.35, 0.2]])[0]
    assert np.allclose(c8 - c0, shift, atol=0.004)  # the mass moved with the shape (meters)
    dabs = convert(r, Shape("d", "fill", {0: a, 8: b}, style="dabs"))
    n0, n8 = len(strokes_at(r, dabs, 0)), len(strokes_at(r, dabs, 8))
    assert n0 == len(dabs.strokes) and n8 == pytest.approx(0.48 * n0, abs=2)
    sid = hatch.strokes[0].id
    moved = strokes_at(r, hatch, 8, offsets={sid: {"dx": 0.05}})
    base = {s.id: s for s in s8}
    got = next(s for s in moved if s.id == sid)
    d = stroke_points(r, got).mean(0) - stroke_points(r, base[sid]).mean(0)
    assert np.allclose(d, to_m(r, [[0.05, 0]])[0], atol=5e-4)


def test_line_strokes_stay_on_their_stretch(r):
    """A line split into strokes: each covers the same stretch of the line on every frame."""
    pts = [[0.2 + 0.02 * i, 0.4 + 0.06 * np.sin(i * 0.8)] for i in range(25)]
    moved = [[x + 0.2, y + 0.1] for x, y in pts]
    b = convert(r, Shape("c", "line", {0: pts, 6: moved}))
    assert len(b.strokes) >= 2
    from inbetween.shapes import to_m
    for s0, s6 in zip(strokes_at(r, b, 0), strokes_at(r, b, 6)):
        d = stroke_points(r, s6).mean(0) - stroke_points(r, s0).mean(0)
        assert np.allclose(d, to_m(r, [[0.2, 0.1]])[0], atol=1e-3)
