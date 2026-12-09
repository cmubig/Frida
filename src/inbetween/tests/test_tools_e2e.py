"""Browser tests of the toolbar and the one Selection tool, in both views: layout and
shortcuts, shape tools, selecting / moving / scaling / rotating, point and tangent-handle
editing, strokes that keep following their shape after stroke edits, and speed.
Needs Playwright with Chromium. Run from src/:  python -m pytest -q inbetween/tests/test_tools_e2e.py"""

import math
import os
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

playwright = pytest.importorskip("playwright.sync_api")

from inbetween.app import State, make_handler  # noqa: E402

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "caches", "vae_brush_final")


@pytest.fixture(scope="module")
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(State(CACHE, "model", ink=False)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/"
    srv.shutdown()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:
            pytest.skip(f"no Chromium: {e}")
        yield b
        b.close()


class Ed:
    """A page of the editor with pointer helpers in paper proportions."""

    def __init__(self, browser, server):
        self.pg = browser.new_page(viewport={"width": 1440, "height": 900})
        self.errors = []
        self.pg.on("pageerror", lambda e: self.errors.append(str(e)))
        self.pg.goto(server)
        self.pg.wait_for_function("S.cfg && S.doc && typeof objectsPointerDown === 'function'")
        self.st = self.pg.locator("#canvas").bounding_box()

    def ev(self, js):
        return self.pg.evaluate(js)

    def scr(self, px, py):  # paper proportions -> page pixels
        v = self.ev("[S.view.ox, S.view.oy, paperW(), paperH()]")
        return self.st["x"] + v[0] + px * v[2], self.st["y"] + v[1] + py * v[3]

    def page_xy(self, sx, sy):  # canvas pixels -> page pixels
        return self.st["x"] + sx, self.st["y"] + sy

    def drag(self, a, b, steps=6, keys=(), page=False, hold=None):
        pa, pb = (a, b) if page else (self.scr(*a), self.scr(*b))
        for k in keys:
            self.pg.keyboard.down(k)
        self.pg.mouse.move(*pa)
        self.pg.mouse.down()
        self.pg.mouse.move(*pb, steps=steps)
        out = self.ev(hold) if hold else None
        self.pg.mouse.up()
        for k in keys:
            self.pg.keyboard.up(k)
        return out

    def click(self, p, keys=(), page=False):
        for k in keys:
            self.pg.keyboard.down(k)
        self.pg.mouse.click(*(p if page else self.scr(*p)))
        for k in keys:
            self.pg.keyboard.up(k)

    def dbl(self, p, page=False):
        self.pg.mouse.dblclick(*(p if page else self.scr(*p)))

    def box(self, sid):  # screen box of a shape at the current frame
        return self.ev(f"boxOf(flatAt(shapeById('{sid}'), S.ui.frame).map(toScreen))")

    def handle(self, hx, hy):  # page position of a transform-box handle; (0, 2) = rotate
        if (hx, hy) == (0, 2):
            h = self.ev("boxHandles(selectionBox()).find(h => h.rot)")
        else:
            h = self.ev(f"boxHandles(selectionBox()).find(h => h.hx === {hx} && h.hy === {hy})")
        return self.page_xy(h["x"], h["y"])

    def ellipse(self, a=(0.2, 0.3), b=(0.4, 0.6)):
        self.ev("setTool('ellipse')")
        self.drag(a, b)
        self.pg.keyboard.press("v")
        return self.ev("S.ui.shapeSel")

    def wait_frames(self):
        self.pg.wait_for_function("S.ui.shapeFramesOk && !S.ui.shapeBusy && !S.ui.shapeDirty", timeout=120000)

    def convert(self, sid):
        self.ev(f"convertShape(shapeById('{sid}'))")
        self.pg.wait_for_function(f"(S.doc.shape_strokes['{sid}'] || []).length > 0", timeout=120000)

    def close(self):
        assert self.errors == []
        self.pg.close()


@pytest.fixture
def ed(browser, server):
    e = Ed(browser, server)
    yield e
    e.close()


def approx(a, b, tol):
    return all(abs(x - y) <= tol for x, y in zip(a, b))


# ----------------------------------------------------------------- toolbar ---
def test_toolbar_layout_and_shortcuts(ed):
    """One Selection tool; order and keys as in After Effects (V, G pen, Q shapes, B, H, Z)."""
    order = ed.ev("[...document.querySelectorAll('.tool')].map(b => b.dataset.tool)")
    assert order == ["selection", "pen", "ellipse", "rect", "brush", "pipette", "markup", "motion", "link", "hand", "zoom"]
    vis = lambda: ed.ev("[...document.querySelectorAll('.tool')].filter(b => !b.hidden).map(b => b.dataset.tool)")  # noqa: E731
    assert vis() == ["selection", "pen", "ellipse", "rect", "brush", "pipette", "markup", "hand", "zoom"]       # Objects
    ed.pg.click('[data-view="strokes"]')
    assert vis() == ["selection", "pen", "brush", "markup", "motion", "link", "hand", "zoom"]        # Strokes
    ed.pg.click('[data-view="objects"]')
    for key, tool in [("v", "selection"), ("g", "pen"), ("b", "brush"), ("h", "hand"), ("z", "zoom"), ("k", "markup"),
                      ("i", "pipette"), ("q", "ellipse"), ("q", "rect"), ("q", "ellipse"), ("v", "selection")]:
        ed.pg.keyboard.press(key)
        assert ed.ev("S.ui.tool") == tool, key
    for key in "ane":  # the old second selection tool, old pen and ellipse keys do nothing now
        ed.pg.keyboard.press(key)
        assert ed.ev("S.ui.tool") == "selection"
    ed.pg.click('[data-view="strokes"]')
    ed.pg.keyboard.press("q")  # Q from the Strokes view goes to Objects with the shape tool
    assert ed.ev("[S.ui.view, S.ui.tool]") == ["objects", "ellipse"]


# ------------------------------------------------------------- shape tools ---
def test_shape_tools(ed):
    """Ellipse (4 anchors with tangent handles; Shift circle; Alt from the centre), Rectangle,
    Pen (click corner, drag curve, click first point closes a fill, Enter leaves a line)."""
    sid = ed.ellipse((0.2, 0.3), (0.4, 0.6))
    sh = ed.ev(f"shapeById('{sid}')")
    assert sh["kind"] == "fill" and len(sh["keys"]["0"]) == 4
    assert all(abs(h[0] + h[2]) < 1e-9 and abs(h[1] + h[3]) < 1e-9 and (abs(h[2]) + abs(h[3])) > 0.01 for h in sh["hs"]["0"])
    b = ed.box(sid)
    a0, a1 = ed.scr(0.2, 0.3), ed.scr(0.4, 0.6)
    assert approx(b, [a0[0] - ed.st["x"], a0[1] - ed.st["y"], a1[0] - ed.st["x"], a1[1] - ed.st["y"]], 2.5)
    # the flattened outline is a true ellipse: every point within 1.5 px of it
    cx, cy, rx, ry = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2, (b[3] - b[1]) / 2
    flat = ed.ev(f"flatAt(shapeById('{sid}'), 0).map(toScreen)")
    assert len(flat) == 32
    assert max(abs(math.hypot((x - cx) / rx, (y - cy) / ry) - 1) * min(rx, ry) for x, y in flat) < 1.5
    ed.ev("setTool('ellipse')")
    ed.drag((0.6, 0.2), (0.75, 0.5), keys=["Shift"])
    c = ed.box(ed.ev("S.ui.shapeSel"))
    assert abs((c[2] - c[0]) - (c[3] - c[1])) < 1.5                                  # Shift: a circle
    ed.drag((0.7, 0.75), (0.75, 0.8), keys=["Alt"])
    d = ed.box(ed.ev("S.ui.shapeSel"))
    ctr = ed.scr(0.7, 0.75)
    assert approx([(d[0] + d[2]) / 2 + ed.st["x"], (d[1] + d[3]) / 2 + ed.st["y"]], ctr, 1.5)   # Alt: from the centre
    ed.pg.keyboard.press("q")
    assert ed.ev("S.ui.tool") == "rect"
    ed.drag((0.05, 0.7), (0.15, 0.9))
    r = ed.ev("shapeById(S.ui.shapeSel)")
    assert len(r["keys"]["0"]) == 4 and not r.get("hs", {}).get("0")
    # Pen: corner, corner, curve (drag), close on the first point
    n = ed.ev("S.doc.shapes.length")
    ed.pg.keyboard.press("g")
    ed.click((0.45, 0.1))
    ed.click((0.55, 0.1))
    ed.drag((0.5, 0.2), (0.45, 0.2))
    assert ed.ev("S.doc.shapes.length") == n                                        # nothing made until it is closed
    ed.click((0.45, 0.1))
    pen = ed.ev("S.doc.shapes[S.doc.shapes.length - 1]")
    assert ed.ev("S.doc.shapes.length") == n + 1 and pen["kind"] == "fill" and len(pen["keys"]["0"]) == 3
    hs = pen["hs"]["0"]
    assert hs[0] == [0, 0, 0, 0] and hs[1] == [0, 0, 0, 0] and abs(hs[2][2]) > 0.01 and abs(hs[2][0] + hs[2][2]) < 1e-6
    # Pen, open: Enter finishes a line
    ed.click((0.8, 0.6)); ed.click((0.9, 0.7)); ed.click((0.8, 0.8))
    ed.pg.keyboard.press("Enter")
    line = ed.ev("S.doc.shapes[S.doc.shapes.length - 1]")
    assert line["kind"] == "line" and len(line["keys"]["0"]) == 3
    # Esc cancels a path in progress
    ed.click((0.3, 0.9)); ed.click((0.35, 0.95))
    ed.pg.keyboard.press("Escape")
    assert ed.ev("S.doc.shapes.length") == n + 2 and ed.ev("S.ui.bez") is None


# --------------------------------------------------- selection: shapes ---
def test_select_move_marquee(ed):
    a = ed.ellipse((0.1, 0.2), (0.25, 0.45))
    b = ed.ellipse((0.4, 0.2), (0.55, 0.45))
    c = ed.ellipse((0.7, 0.6), (0.85, 0.85))
    sel = lambda: sorted(ed.ev("[...S.ui.shapeSels]"))  # noqa: E731
    ed.click((0.17, 0.3)); assert sel() == [a]
    ed.click((0.47, 0.3), keys=["Shift"]); assert sel() == sorted([a, b])            # Shift adds
    ed.click((0.47, 0.3), keys=["Shift"]); assert sel() == [a]                        # Shift removes
    ed.click((0.95, 0.1)); assert sel() == []                                         # empty space deselects
    # the dashed rectangle starts from ANY empty spot, every time, and selects what it touches
    for start, end, want in [((0.02, 0.05), (0.3, 0.3), [a]), ((0.6, 0.05), (0.05, 0.5), sorted([a, b])),
                             ((0.98, 0.98), (0.75, 0.7), [c]), ((0.3, 0.6), (0.6, 0.9), []),
                             ((0.33, 0.1), (0.9, 0.7), sorted([b, c]))]:
        kind = ed.drag(start, end, hold="drag && drag.kind")
        assert kind == "objmarq", start
        assert sel() == sorted(want), (start, end)
    ed.drag((0.02, 0.05), (0.3, 0.5), keys=["Shift"]); assert sel() == sorted([a, b, c])   # Shift+drag adds
    ed.click((0.95, 0.1))
    # Alt: lasso, around b only (a rectangle between a and c would catch nothing else either)
    ed.pg.keyboard.down("Alt")
    ed.pg.mouse.move(*ed.scr(0.36, 0.15)); ed.pg.mouse.down()
    for q in [(0.6, 0.15), (0.6, 0.5), (0.36, 0.5), (0.36, 0.17)]:
        ed.pg.mouse.move(*ed.scr(*q), steps=5)
    ed.pg.mouse.up(); ed.pg.keyboard.up("Alt")
    assert sel() == [b]
    # drag moves the selection together; one undo step; on another frame it keys the shapes
    ed.click((0.17, 0.3)); ed.click((0.47, 0.3), keys=["Shift"])
    ba, bb = ed.box(a), ed.box(b)
    ed.drag((0.17, 0.3), (0.17, 0.5))
    dy = ed.scr(0, 0.5)[1] - ed.scr(0, 0.3)[1]
    assert approx(ed.box(a), [ba[0], ba[1] + dy, ba[2], ba[3] + dy], 1.5) and approx(ed.box(b), [bb[0], bb[1] + dy, bb[2], bb[3] + dy], 1.5)
    ed.pg.keyboard.press("Control+z")
    assert approx(ed.box(a), ba, 0.01) and approx(ed.box(b), bb, 0.01)
    ed.ev("goto(6)")
    ed.click((0.95, 0.1)); ed.drag((0.17, 0.3), (0.3, 0.3))
    assert sorted(ed.ev(f"Object.keys(shapeById('{a}').keys)")) == ["0", "6"] and ed.ev(f"Object.keys(shapeById('{b}').keys)") == ["0"]
    ed.ev("goto(3)")
    mid = ed.box(a)
    assert abs(mid[0] - (ba[0] + (ed.scr(0.3, 0)[0] - ed.scr(0.17, 0)[0]) / 2)) < 1.5       # tweened halfway
    # arrows nudge (Shift: 10 px); Ctrl+D duplicates; Alt+drag moves a copy; Delete removes
    ed.ev("goto(0)"); ed.click((0.47, 0.3))
    b0 = ed.box(b)
    ed.pg.keyboard.press("ArrowRight"); ed.pg.keyboard.press("Shift+ArrowDown")
    assert approx(ed.box(b), [b0[0] + 1, b0[1] + 10, b0[2] + 1, b0[3] + 10], 0.05)
    n = ed.ev("S.doc.shapes.length")
    ed.pg.keyboard.press("Control+d")
    assert ed.ev("S.doc.shapes.length") == n + 1 and sel() != [b]
    ed.click((0.77, 0.7))
    ed.drag((0.77, 0.7), (0.5, 0.75), keys=["Alt"])
    assert ed.ev("S.doc.shapes.length") == n + 2 and approx(ed.box(c)[:2], ed.ev(f"boxOf(flatAt(shapeById('{c}'), 0).map(toScreen))")[:2], 0.01)
    assert sel() != [c]                                                                # the copy is selected and moved
    ed.pg.keyboard.press("Delete")
    assert ed.ev("S.doc.shapes.length") == n + 1 and sel() == []


def test_transform_box(ed):
    """Scale handles (Shift: proportions, Alt: from the centre), rotate handle (Shift: 15 degrees)."""
    sid = ed.ellipse((0.3, 0.3), (0.5, 0.5))
    b0 = ed.box(sid)
    w, h = b0[2] - b0[0], b0[3] - b0[1]
    se = ed.handle(1, 1)
    ed.drag(se, (se[0] + w, se[1] + h / 2), page=True)                 # free scale: NW corner stays
    b1 = ed.box(sid)
    assert approx(b1, [b0[0], b0[1], b0[2] + w, b0[3] + h / 2], 1.5)
    hs = ed.ev(f"shapeById('{sid}').hs[0]")
    assert abs(abs(hs[0][3]) / abs(hs[1][2]) - (b1[3] - b1[1]) / (b1[2] - b1[0]) * ed.ev("paperW()/paperH()")) < 0.03  # handles scaled too
    ed.pg.keyboard.press("Control+z")
    assert approx(ed.box(sid), b0, 0.01)
    se = ed.handle(1, 1)
    ed.drag(se, (se[0] + w, se[1] + 5), page=True, keys=["Shift"])     # Shift: proportions kept
    b2 = ed.box(sid)
    assert abs((b2[2] - b2[0]) / (b2[3] - b2[1]) - w / h) < 0.02 and abs((b2[2] - b2[0]) - 2 * w) < 2
    ed.pg.keyboard.press("Control+z")
    e = ed.handle(1, 0)
    ed.drag(e, (e[0] + 30, e[1]), page=True, keys=["Alt"])             # Alt: about the centre
    b3 = ed.box(sid)
    assert approx(b3, [b0[0] - 30, b0[1], b0[2] + 30, b0[3]], 1.5)
    ed.pg.keyboard.press("Control+z")
    # rotate a non-square shape by a quarter turn: the box's width and height swap about its centre
    n = ed.handle(0, -1)
    ed.drag(n, (n[0], n[1] + h / 4), page=True)
    b4 = ed.box(sid)
    w4, h4 = b4[2] - b4[0], b4[3] - b4[1]
    cx, cy = (b4[0] + b4[2]) / 2 + ed.st["x"], (b4[1] + b4[3]) / 2 + ed.st["y"]
    rot = ed.handle(0, 2)
    assert abs(rot[1] - (b4[3] + ed.st["y"] + 26)) < 0.5               # under the box, as in ToonSquid
    r = rot[1] - cy
    ed.drag(rot, (cx - r, cy), page=True, steps=12)                    # from below to the left: a quarter turn clockwise
    b5 = ed.box(sid)
    assert abs((b5[2] - b5[0]) - h4) < 2 and abs((b5[3] - b5[1]) - w4) < 2
    assert approx([(b5[0] + b5[2]) / 2, (b5[1] + b5[3]) / 2], [(b4[0] + b4[2]) / 2, (b4[1] + b4[3]) / 2], 1.5)
    ed.pg.keyboard.press("Control+z")
    rot = ed.handle(0, 2)
    a = math.radians(90 - 40)                                           # drag to 40 degrees off: Shift snaps to 45
    ed.drag(rot, (cx - r * math.cos(a), cy + r * math.sin(a)), page=True, steps=12, keys=["Shift"])
    p0 = ed.ev(f"toScreen(shapeAt(shapeById('{sid}'), 0)[0])")
    ed.pg.keyboard.press("Control+z")
    q0 = ed.ev(f"toScreen(shapeAt(shapeById('{sid}'), 0)[0])")
    c = [cx - ed.st["x"], cy - ed.st["y"]]
    turned = math.degrees(math.atan2(p0[1] - c[1], p0[0] - c[0]) - math.atan2(q0[1] - c[1], q0[0] - c[0])) % 360
    assert abs(turned - 45) < 0.5
    # cursors tell what a press will do
    ed.pg.mouse.move(*ed.handle(1, 1)); assert ed.ev("cv.style.cursor") == "nwse-resize"
    ed.pg.mouse.move(*ed.handle(0, 2)); assert ed.ev("cv.style.cursor") == "grab"
    ed.pg.mouse.move(*ed.scr(0.4, 0.4)); assert ed.ev("cv.style.cursor") == "move"
    ed.pg.mouse.move(*ed.scr(0.9, 0.9)); assert ed.ev("cv.style.cursor") == "default"


# -------------------------------------------------------- points & handles ---
def test_points_and_tangent_handles(ed):
    sid = ed.ellipse((0.3, 0.3), (0.6, 0.7))
    ed.ev("goto(8)"); ed.drag((0.45, 0.5), (0.5, 0.5)); ed.ev("goto(0)")              # a second key
    ed.dbl((0.45, 0.5))
    assert ed.ev("S.ui.pointMode") == sid
    pt = lambda i, f=0: ed.ev(f"toScreen(shapeAt(shapeById('{sid}'), {f})[{i}])")  # noqa: E731
    hd = lambda i, k: ed.ev(f"(() => {{ const g = shapeGeom(shapeById('{sid}'), S.ui.frame); return toScreen([g.p[{i}][0] + g.h[{i}][{k}], g.p[{i}][1] + g.h[{i}][{k + 1}]]); }})()")  # noqa: E731
    hs = lambda i: ed.ev(f"shapeGeom(shapeById('{sid}'), S.ui.frame).h[{i}]")  # noqa: E731
    # drag one point: only that point moves
    p0, p1 = pt(0), pt(1)
    ed.drag(ed.page_xy(*p0), ed.page_xy(p0[0] + 30, p0[1] + 10), page=True)
    assert approx(pt(0), [p0[0] + 30, p0[1] + 10], 1) and approx(pt(1), p1, 0.01)
    assert ed.ev("[...S.ui.ptSel]") == [0]
    # drag a tangent handle: the opposite one stays in line and keeps its length
    out0, in0 = hd(1, 2), hd(1, 0)
    len_in = math.hypot(in0[0] - p1[0], in0[1] - p1[1])
    ed.drag(ed.page_xy(*out0), ed.page_xy(out0[0] - 20, out0[1] + 40), page=True)
    out1, in1 = hd(1, 2), hd(1, 0)
    assert approx(out1, [out0[0] - 20, out0[1] + 40], 1)
    u, v = [out1[0] - p1[0], out1[1] - p1[1]], [in1[0] - p1[0], in1[1] - p1[1]]
    assert abs(u[0] * v[1] - u[1] * v[0]) < 1e-3 * math.hypot(*u) * math.hypot(*v) + 1e-6 and u[0] * v[0] + u[1] * v[1] < 0
    assert abs(math.hypot(*v) - len_in) < 0.5
    # Alt+drag a handle breaks the pair: the other side does not move; and it stays broken afterwards
    ed.drag(ed.page_xy(*out1), ed.page_xy(out1[0] + 35, out1[1]), page=True, keys=["Alt"])
    assert approx(hd(1, 0), in1, 0.01)
    out2 = hd(1, 2)
    ed.drag(ed.page_xy(*out2), ed.page_xy(out2[0], out2[1] - 15), page=True)
    assert approx(hd(1, 0), in1, 0.01)
    # Alt+click a point: smooth -> corner -> smooth
    p2 = pt(2)
    ed.click(ed.page_xy(*p2), page=True, keys=["Alt"]); assert hs(2) == [0, 0, 0, 0]
    ed.click(ed.page_xy(*p2), page=True, keys=["Alt"])
    h2 = hs(2)
    assert abs(h2[2]) + abs(h2[3]) > 0.01 and abs(h2[0] * h2[3] - h2[1] * h2[2]) < 1e-6
    # Alt+drag from a corner point pulls out a mirrored pair
    ed.click(ed.page_xy(*p2), page=True, keys=["Alt"]); assert hs(2) == [0, 0, 0, 0]
    ed.drag(ed.page_xy(*p2), ed.page_xy(p2[0], p2[1] - 40), page=True, keys=["Alt"])
    h2 = hs(2)
    assert abs(h2[0] + h2[2]) < 1e-6 and abs(h2[1] + h2[3]) < 1e-6 and abs(h2[3]) > 0.01 and approx(pt(2), p2, 0.01)
    # double-click the outline adds a point on every key without changing the curve
    before = {f: ed.ev(f"flatAt(shapeById('{sid}'), {f}).map(toScreen)") for f in (0, 8)}
    mid = ed.ev(f"toScreen(cubicAt(segsOf(shapeAt(shapeById('{sid}'), 0), shapeGeom(shapeById('{sid}'), 0).h, true)[3], 0.5))")
    ed.dbl(ed.page_xy(*mid), page=True)
    assert ed.ev(f"Object.values(shapeById('{sid}').keys).map(k => k.length)") == [5, 5] and ed.ev("[...S.ui.ptSel]") == [4]
    for f in (0, 8):
        after = ed.ev(f"flatAt(shapeById('{sid}'), {f}).map(toScreen)")
        far = max(min(math.hypot(x - a, y - b) for a, b in after) for x, y in before[f])
        assert far < 4, (f, far)
    # the dashed rectangle selects points; arrows nudge them; Delete removes them from every key
    b = ed.box(sid)
    ed.drag(ed.page_xy(b[0] - 20, b[1] - 20), ed.page_xy(b[2] + 20, (b[1] + b[3]) / 2 - 30), page=True)
    picked = sorted(ed.ev("[...S.ui.ptSel]"))
    assert len(picked) >= 1 and all(pt(i)[1] < (b[1] + b[3]) / 2 - 29 for i in picked)
    y0 = pt(picked[0])[1]
    ed.pg.keyboard.press("Shift+ArrowUp")
    assert abs(pt(picked[0])[1] - (y0 - 10)) < 0.05
    ed.click(ed.page_xy(*pt(4)), page=True)
    ed.pg.keyboard.press("Delete")
    assert ed.ev(f"Object.values(shapeById('{sid}').keys).map(k => k.length)") == [4, 4]
    assert ed.ev(f"Object.values(shapeById('{sid}').hs).map(k => k.length)") == [4, 4]
    # Esc leaves the points; the shape stays selected with its box
    ed.pg.keyboard.press("Escape")
    assert ed.ev("S.ui.pointMode") is None and ed.ev("S.ui.shapeSel") == sid and ed.ev("selectionBox() !== null")


# ------------------------------------------- strokes follow, edits survive ---
def test_strokes_follow_shape_after_stroke_edits(ed):
    """The reported bug: after editing a stroke the shape must stay editable and the whole mass,
    the edited stroke included, must follow it. Also: editing the FIRST key moves the strokes."""
    sid = ed.ellipse((0.2, 0.3), (0.4, 0.6))
    ed.convert(sid)
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    ids = ed.ev("S.ui.shapeFrames[0].map(s => s.id)")
    assert len(ids) > 8
    cen = lambda f=0: {s["id"]: s["c"] for s in ed.ev(f"S.ui.shapeFrames[{f}].map(s => ({{id: s.id, c: toScreen(center(s))}}))")}  # noqa: E731
    c0 = cen()
    one = ids[len(ids) // 2]
    # edit one stroke: drag it 30 px right
    p = c0[one]
    ed.drag(ed.page_xy(*p), ed.page_xy(p[0] + 30, p[1]), page=True); ed.wait_frames()
    c1 = cen()
    assert approx(c1[one], [p[0] + 30, p[1]], 1.5)
    assert all(approx(c1[i], c0[i], 0.05) for i in ids if i != one)
    # back in Objects the shape is NOT locked: move it on its first (only) key
    ed.pg.click('[data-view="objects"]')
    ed.click((0.3, 0.45)); assert ed.ev("S.ui.shapeSel") == sid
    ed.drag((0.3, 0.45), (0.6, 0.55))
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    d = [ed.scr(0.6, 0.55)[0] - ed.scr(0.3, 0.45)[0], ed.scr(0.6, 0.55)[1] - ed.scr(0.3, 0.45)[1]]
    c2 = cen()
    assert sorted(c2) == sorted(ids)
    for i in ids:  # every stroke followed, the edited one with its edit
        assert approx(c2[i], [c1[i][0] + d[0], c1[i][1] + d[1]], 1.5), i
    # scale the shape x2 about its top-left on frame 8: on that frame the edit is twice as large
    ed.pg.click('[data-view="objects"]'); ed.ev("goto(8)")
    ed.click((0.6, 0.55))
    b = ed.box(sid)
    se = ed.handle(1, 1)
    ed.drag(se, (se[0] + (b[2] - b[0]), se[1] + (b[3] - b[1])), page=True)
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    c8 = cen(8)
    assert sorted(c8) == sorted(ids)
    for i in ids:
        want = [b[0] + 2 * (c2[i][0] - b[0]), b[1] + 2 * (c2[i][1] - b[1])]
        assert approx(c8[i], want, 3), (i, c8[i], want)
    assert approx(cen(0)[one], c2[one], 0.5)                           # frame 1 unchanged
    # edit the stroke again on the scaled frame: 40 px there = 20 px at rest
    p8 = c8[one]
    ed.drag(ed.page_xy(*p8), ed.page_xy(p8[0], p8[1] + 40), page=True); ed.wait_frames()
    assert approx(cen(8)[one], [p8[0], p8[1] + 40], 2) and approx(cen(0)[one], [c2[one][0], c2[one][1] + 20], 2)
    # reshape a point of the outline: the mass still follows (strokes near that side move)
    ed.pg.click('[data-view="objects"]'); ed.ev("goto(0)")
    ed.dbl((0.6, 0.55))
    assert ed.ev("S.ui.pointMode") == sid
    right = ed.ev(f"toScreen(shapeAt(shapeById('{sid}'), 0)[0])")
    ed.drag(ed.page_xy(*right), ed.page_xy(right[0] + 60, right[1]), page=True)
    ed.pg.keyboard.press("Escape")
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    c3 = cen(0)
    moved = [c3[i][0] - (c1[i][0] + d[0]) for i in ids if i != one]
    assert max(moved) > 15 and min(moved) > -1                         # pulled toward the dragged side
    assert sorted(c3) == sorted(ids)


def test_strokes_view_selection(ed):
    """The same Selection tool in the Strokes view: generated and drawn strokes, the dashed
    rectangle from empty space every time, the box on several strokes, a drawn stroke's points."""
    sid = ed.ellipse((0.15, 0.25), (0.35, 0.55))
    ed.convert(sid)
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    ed.ev("""(() => { const mk = (id, xt, yt) => ({id, order: 1, color: [0.1, 0.1, 0.1], xt, yt, a: 0,
        vertices: [[0, 0], [0.01, 0.001], [0.02, 0], [0.03, 0.001]], kappa: [0.5, 0.5], z: [0.6, 0.6, 0.6, 0.6]});
        S.doc.keys[0].strokes.push(mk('d1', 0.6, 0.3), mk('d2', 0.6, 0.7)); changed(); renderAll(); })()""")
    n = ed.ev("S.ui.shapeFrames[0].length")
    for start, end in [((0.02, 0.02), (0.5, 0.98)), ((0.98, 0.98), (0.02, 0.02)), ((0.45, 0.1), (0.9, 0.5)), ((0.9, 0.9), (0.5, 0.55))]:
        kind = ed.drag(start, end, hold="drag && drag.kind")
        assert kind == "objmarq", start
    ed.drag((0.02, 0.02), (0.98, 0.98))
    assert ed.ev("S.ui.genSels.size") == n and sorted(ed.ev("[...S.ui.sel]")) == ["d1", "d2"]
    ed.click((0.9, 0.05))
    assert ed.ev("S.ui.genSels.size") == 0 and ed.ev("S.ui.sel.size") == 0
    ed.drag((0.02, 0.02), (0.4, 0.98))                                  # only the shape's strokes
    assert ed.ev("S.ui.genSels.size") == n and ed.ev("S.ui.sel.size") == 0
    # rotate them all a quarter turn with the round handle: each stroke turns, the group keeps its centre
    b = ed.ev("selectionBox()")
    cx, cy = (b[0] + b[2]) / 2 + ed.st["x"], (b[1] + b[3]) / 2 + ed.st["y"]
    a0 = ed.ev("Object.fromEntries(S.ui.shapeFrames[0].map(s => [s.id, s.a]))")
    rot = ed.handle(0, 2)
    ed.drag(rot, (cx - (rot[1] - cy), cy), page=True, steps=12); ed.wait_frames()
    a1 = ed.ev("Object.fromEntries(S.ui.shapeFrames[0].map(s => [s.id, s.a]))")
    for i in a0:
        assert abs(((a0[i] - a1[i]) - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi) < 0.03, i
    b2 = ed.ev("selectionBox()")
    assert approx([(b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2], [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2], 4)
    assert abs((b2[2] - b2[0]) - (b[3] - b[1])) < 8
    assert ed.ev("Object.keys(S.doc.stroke_offsets).length") == n
    ed.pg.keyboard.press("Control+z"); ed.pg.wait_for_timeout(100); ed.wait_frames()
    assert ed.ev("Object.keys(S.doc.stroke_offsets).length") == 0
    # drawn strokes: click selects, drag moves (as before); double-click goes into the points; Esc out
    ed.click((0.9, 0.05))
    d1 = ed.ev("strokeScreenPath(S.doc.keys[0].strokes[0])[16].slice(0, 2)")
    ed.click(ed.page_xy(*d1), page=True)
    assert ed.ev("[...S.ui.sel]") == ["d1"] and ed.ev("S.ui.genSels.size") == 0
    ed.dbl(ed.page_xy(*d1), page=True)
    assert ed.ev("tool()") == "subselection" and ed.ev("S.ui.tool") == "selection"
    v = ed.ev("Geo.toCanvas(S.doc.keys[0].strokes[0].vertices, S.doc.keys[0].strokes[0], S.cfg).map(toScreen)[3].slice(0, 2)")
    ed.drag(ed.page_xy(*v), ed.page_xy(v[0] + 10, v[1] + 25), page=True)
    v2 = ed.ev("Geo.toCanvas(S.doc.keys[0].strokes[0].vertices, S.doc.keys[0].strokes[0], S.cfg).map(toScreen)[3].slice(0, 2)")
    assert approx(v2, [v[0] + 10, v[1] + 25], 1.5)
    ed.pg.keyboard.press("Escape")
    assert ed.ev("tool()") == "selection"


# -------------------------------------------------------------------- speed ---
def test_speed(ed):
    """Dragging stays under a frame's budget with many shapes; converting and placing are quick."""
    ed.ev("""(() => { for (let i = 0; i < 40; i++) { const x = 0.05 + 0.09 * (i % 10), y = 0.1 + 0.2 * Math.floor(i / 10);
        const g = ellipseGeom([x, y], [x + 0.07, y + 0.15]); S.ui.shapeSel = null; newShape('fill', g.p, g.h); } })()""")
    assert ed.ev("S.doc.shapes.length") == 40
    ed.pg.keyboard.press("Control+a")
    assert ed.ev("S.ui.shapeSels.size") == 40
    ms = ed.ev("""(() => { const e = {shiftKey: false, altKey: false};
        drag = { kind: 'objmove', x0: 100, y0: 100, moved: true, dup: false, orig: snapShapes() };
        const t = performance.now();
        for (let i = 0; i < 100; i++) { drag.x1 = 100 + i; drag.y1 = 100 + i; objectsPointerMove(100 + i, 100 + i, e); }
        const dt = (performance.now() - t) / 100; drag = null; return dt; })()""")
    assert ms < 16, f"moving 40 shapes takes {ms:.1f} ms per pointer event"
    ms = ed.ev("""(() => { const t = performance.now(); for (let i = 0; i < 100; i++) objectsHover(300 + i, 300); return (performance.now() - t) / 100; })()""")
    assert ms < 4, f"hover takes {ms:.1f} ms"
    ed.ev("S.ui.shapeSel = 'sh1'")
    t = time.time(); ed.convert("sh1"); conv = time.time() - t
    ed.ev("goto(23); S.ui.shapeSel = 'sh1'; nudge(40, 0); goto(0)")
    t = time.time(); ed.pg.click('[data-view="strokes"]'); ed.wait_frames(); place = time.time() - t
    assert ed.ev("Object.keys(S.ui.shapeFrames).length") == 24
    assert conv < 8 and place < 6, (conv, place)


# ------------------------------------------- motion: turning, paths, Markup ---
def _spoke(ed, sid, f, i=0):
    """Screen angle (degrees) and length of the spoke from the shape's centre to anchor i on frame f."""
    v = ed.ev(f"(() => {{ const P = shapeAt(shapeById('{sid}'), {f}).map(toScreen), c = centroid(P); return [P[{i}][0] - c[0], P[{i}][1] - c[1]]; }})()")
    return math.degrees(math.atan2(v[1], v[0])), math.hypot(*v)


def test_turning_tween_and_extra_turns(ed):
    """A shape rotated on its next key turns as a body in between (it does not collapse), extra
    turns are a number, and a key made inside the span splits the turning."""
    sid = ed.ellipse((0.35, 0.3), (0.65, 0.5))
    a0, r0 = _spoke(ed, sid, 0)
    ed.ev("goto(8)"); ed.click((0.5, 0.4))
    b = ed.box(sid)
    cx, cy = (b[0] + b[2]) / 2 + ed.st["x"], (b[1] + b[3]) / 2 + ed.st["y"]
    rot = ed.handle(0, 2)
    ed.drag(rot, (cx - (rot[1] - cy), cy), page=True, steps=12)          # a quarter turn clockwise
    assert abs((_spoke(ed, sid, 8)[0] - a0) % 360 - 90) < 1
    for f in range(1, 8):                                                 # in between: turned f/8 of the way, same size
        a, r = _spoke(ed, sid, f)
        assert abs((a - a0) % 360 - 90 * f / 8) < 1 and abs(r - r0) < 1, f
    assert "Turns 90° clockwise" in ed.pg.inner_text("#props")
    ed.pg.fill('[data-obj="turns"]', "1"); ed.pg.keyboard.press("Tab")
    assert ed.ev(f"shapeById('{sid}').spins['0-8']") == 1
    assert abs((_spoke(ed, sid, 4)[0] - a0) % 360 - 225) < 1              # (90 + 360) / 2
    assert "Turns 450° clockwise" in ed.pg.inner_text("#props")
    # a key made on frame 4 keeps the motion: the turning is split over the two new spans
    before = {f: _spoke(ed, sid, f)[0] for f in range(9)}
    ed.ev("goto(4)"); ed.pg.keyboard.press("ArrowRight")
    assert sorted(ed.ev(f"Object.keys(shapeById('{sid}').keys)")) == ["0", "4", "8"]
    tot = ed.ev(f"(spanTurn(shapeById('{sid}'), 0, 4) + spanTurn(shapeById('{sid}'), 4, 8)) * 180 / Math.PI")
    assert abs(tot - 450) < 1
    for f in range(9):
        assert abs((_spoke(ed, sid, f)[0] - before[f] + 180) % 360 - 180) < 1.5, f
    # a shape that only moves or squashes tweens exactly as before: straight
    ed.ev("goto(0)")
    s2 = ed.ellipse((0.1, 0.7), (0.2, 0.9))
    ed.ev("goto(8)"); ed.click((0.15, 0.8)); ed.drag((0.15, 0.8), (0.3, 0.75))
    k = ed.ev(f"shapeById('{s2}').keys")
    mid = ed.ev(f"shapeAt(shapeById('{s2}'), 4)")
    assert all(abs(m[j] - (p[j] + q[j]) / 2) < 1e-9 for m, p, q in zip(mid, k["0"], k["8"]) for j in (0, 1))


def _mark(ed, pts):
    ed.pg.mouse.move(*ed.scr(*pts[0])); ed.pg.mouse.down()
    for q in pts[1:]:
        ed.pg.mouse.move(*ed.scr(*q), steps=2)
    ed.pg.mouse.up()


def test_markup_on_shapes(ed):
    """One key and an arrow are a motion: the shape travels along the approved arrow and ends
    where it ends; a loop adds turns; a note sets the spacing; the strokes do the same."""
    sid = ed.ellipse((0.1, 0.55), (0.25, 0.85))
    c0 = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 0))")
    ed.click((0.9, 0.1))                                                  # nothing selected: the arrow finds its shape
    ed.pg.keyboard.press("k")
    arc = [(c0[0] + 0.6 * i / 20, c0[1] - 0.5 * math.sin(math.pi * i / 20)) for i in range(21)]
    _mark(ed, arc)
    P = ed.ev("({a: S.ui.plan.a, b: S.ui.plan.b, obj: S.ui.plan.obj, ids: S.ui.plan.ids, items: S.ui.plan.items.map(i => [i.kind, i.state])})")
    assert P == {"a": 0, "b": 23, "obj": True, "ids": [sid], "items": [["path", "proposed"]]}
    assert ed.ev(f"Object.keys(shapeById('{sid}').keys)") == ["0"]        # nothing changes until it is approved
    ed.pg.click('[data-chip-ok="0"]')
    sh = ed.ev(f"shapeById('{sid}')")
    assert sorted(sh["keys"], key=int) == ["0", "23"] and list(sh["paths"]) == ["0-23"]
    c23 = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 23))")
    assert approx(c23, [c0[0] + 0.6, c0[1]], 0.01)                        # it ends where the arrow ends
    c12 = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 12))")
    assert c12[1] < c0[1] - 0.4 and abs(c12[0] - (c0[0] + 0.31)) < 0.04   # over the top of the arc, not straight across
    # a loop on the shape: 2 turns, proposed then approved; the arrow stays approved
    ed.ev("goto(0)")
    _mark(ed, [(c0[0] + 0.05 * math.cos(t), c0[1] + 0.07 * math.sin(t)) for t in [i / 49 * 4.2 * math.pi for i in range(50)]])
    assert ed.ev("S.ui.plan.items.map(i => [i.kind, i.state, i.turns || 0])") == [["path", "approved", 0], ["spin", "proposed", 2]]
    ed.pg.click(".chip.proposed [data-chip-ok]")
    assert ed.ev(f"shapeById('{sid}').spins") == {"0-23": 2}
    a0, r0 = _spoke(ed, sid, 0)
    a12, r12 = _spoke(ed, sid, 12)
    assert abs((a12 - a0) % 360 - (720 * 12 / 23) % 360) < 1.5 and abs(r12 - r0) < 1
    # a written note: slow in -> the spacing chart of the span
    ed.pg.mouse.dblclick(*ed.scr(0.5, 0.9))
    ed.pg.keyboard.type("slows down"); ed.pg.keyboard.press("Enter")
    assert ["timing", "proposed"] in ed.ev("S.ui.plan.items.map(i => [i.kind, i.state])")
    ed.pg.click(".chip.proposed [data-chip-ok]")
    assert len(ed.ev("S.doc.timing['0-23']")) == 22
    assert ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 3))")[0] > c0[0] + 0.3   # most of the way early, then it settles
    # undo takes one approval back at a time
    ed.pg.keyboard.press("Control+z")
    assert ed.ev("S.doc.timing['0-23'] === undefined") and ed.ev(f"shapeById('{sid}').spins") == {"0-23": 2}
    # the strokes made from the shape travel and turn exactly as the shape does
    ed.pg.keyboard.press("v"); ed.convert(sid)
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    ang0 = ed.ev("Object.fromEntries(S.ui.shapeFrames[0].map(s => [s.id, s.a]))")
    for f in (6, 12, 23):
        got = ed.ev(f"(() => {{ const L = S.ui.shapeFrames[{f}]; return [L.reduce((t, s) => t + center(s)[0], 0) / L.length, L.reduce((t, s) => t + center(s)[1], 0) / L.length]; }})()")
        m0 = ed.ev("(() => { const L = S.ui.shapeFrames[0]; return [L.reduce((t, s) => t + center(s)[0], 0) / L.length, L.reduce((t, s) => t + center(s)[1], 0) / L.length]; })()")
        want = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), {f}))")
        turn = math.radians(720 * f / 23)
        # the strokes' mean sits off the anchors' centre by a fixed offset that turns with the body
        off = [(m0[0] - c0[0]) * ed.ev("aspect()"), m0[1] - c0[1]]
        exp = [want[0] + (off[0] * math.cos(turn) - off[1] * math.sin(turn)) / ed.ev("aspect()"), want[1] + off[0] * math.sin(turn) + off[1] * math.cos(turn)]
        assert approx(got, exp, 0.012), (f, got, exp)
        angs = ed.ev(f"Object.fromEntries(S.ui.shapeFrames[{f}].map(s => [s.id, s.a]))")
        d = [((ang0[i] - angs[i]) - turn + math.pi) % (2 * math.pi) - math.pi for i in ang0]   # a decreases clockwise
        assert max(abs(x) for x in d) < 0.06, (f, max(abs(x) for x in d))


def test_markup_ends_on_an_existing_key_and_later_frame(ed):
    sid = ed.ellipse((0.1, 0.1), (0.2, 0.3))
    c0 = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 0))")
    # on a later frame, the motion ends on that frame
    ed.ev("goto(10)"); ed.pg.keyboard.press("k")
    _mark(ed, [(c0[0] + 0.3 * i / 10, c0[1] + 0.2 * i / 10) for i in range(11)])
    assert ed.ev("[S.ui.plan.a, S.ui.plan.b]") == [0, 10]
    ed.pg.click('[data-chip-ok="0"]')
    assert approx(ed.ev(f"centroid(shapeById('{sid}').keys[10])"), [c0[0] + 0.3, c0[1] + 0.2], 0.01)
    # a key the animator made stays where it is: a second arrow only bends the way there
    ed.pg.keyboard.press("v"); ed.ev("goto(20)"); ed.click((c0[0] + 0.3, c0[1] + 0.2)); ed.drag((c0[0] + 0.3, c0[1] + 0.2), (0.8, 0.8))
    k20 = ed.ev(f"centroid(shapeById('{sid}').keys[20])")
    ed.ev("goto(14)"); ed.pg.keyboard.press("k")
    c10 = ed.ev(f"centroid(shapeById('{sid}').keys[10])")
    _mark(ed, [(c10[0] + 0.1 * i / 10, c10[1] + 0.3 * math.sin(math.pi * i / 10)) for i in range(11)])
    assert ed.ev("[S.ui.plan.a, S.ui.plan.b, S.ui.plan.open]") == [10, 20, False]
    ed.pg.click(".chip.proposed [data-chip-ok]")
    assert approx(ed.ev(f"centroid(shapeById('{sid}').keys[20])"), k20, 1e-9)
    mid = ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 15))")
    straight = [(c10[0] + k20[0]) / 2, (c10[1] + k20[1]) / 2]
    assert math.hypot(mid[0] - straight[0], mid[1] - straight[1]) > 0.05   # bent, and it still arrives on the key
    # Straight path in Properties removes it
    ed.pg.keyboard.press("v"); ed.click(tuple(mid))
    ed.pg.click('[data-obj="straight"]')
    assert approx(ed.ev(f"centroid(shapeAt(shapeById('{sid}'), 15))"), straight, 1e-6)
    # without a shape there is nothing to plan
    ed.click((0.95, 0.05)); ed.pg.keyboard.press("Delete")


def test_onion_eyedropper_hatch(ed):
    a = ed.ellipse((0.1, 0.2), (0.3, 0.5))
    b = ed.ellipse((0.5, 0.2), (0.7, 0.5))
    ed.ev(f"shapeById('{a}').color = [0.1, 0.5, 0.9]; renderAll()")
    ed.pg.keyboard.press("i")
    assert ed.ev("S.ui.tool") == "pipette"
    ed.click((0.2, 0.35))                                                 # b is selected: it takes a's colour
    assert ed.ev(f"shapeById('{b}').color") == [0.1, 0.5, 0.9]
    ed.ev("setTool('rect')"); ed.drag((0.75, 0.6), (0.9, 0.8))
    assert ed.ev("shapeById(S.ui.shapeSel).color") == [0.1, 0.5, 0.9]     # and so do new shapes
    # onion skin: the keys before and after this frame are drawn as outlines (O switches it)
    ed.pg.keyboard.press("v"); ed.ev("goto(8)"); ed.click((0.2, 0.35)); ed.drag((0.2, 0.35), (0.2, 0.75)); ed.ev("goto(4)")
    px = lambda: ed.ev("(() => { const [x, y] = toScreen(shapeById('%s').keys[0][0]); const d = cv.width / cv.clientWidth; return [...ctx.getImageData(Math.round(x * d), Math.round(y * d), 1, 1).data]; })()" % a)  # noqa: E731
    ed.click((0.95, 0.95))
    on = px()
    ed.pg.keyboard.press("o")
    off = px()
    assert off[:3] == [255, 255, 255] and on[:3] != [255, 255, 255]
    ed.pg.keyboard.press("o")
    # hatch angle: the strokes are made again in the new direction
    ed.ev("goto(0)"); ed.click((0.6, 0.35)); ed.convert(b)
    a30 = ed.ev(f"S.doc.shape_strokes['{b}'][0].a")
    ed.ev("""(() => { const el = document.querySelector('[data-obj="angle"]'); el.value = -45; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); })()""")
    ed.pg.wait_for_function(f"Math.abs(S.doc.shape_strokes['{b}'][0].a - ({a30})) > 0.5", timeout=60000)
    assert abs(abs(ed.ev(f"S.doc.shape_strokes['{b}'][0].a") - a30) - math.radians(75)) < 0.05
    n0 = ed.ev(f"S.doc.shape_strokes['{b}'].length")
    ed.ev("""(() => { const el = document.querySelector('[data-obj="spacing"]'); el.value = 10; el.dispatchEvent(new Event('input')); el.dispatchEvent(new Event('change')); })()""")
    ed.pg.wait_for_function(f"S.doc.shape_strokes['{b}'].length < {n0}", timeout=60000)


def test_stroke_colour_shows_in_ink_mode(ed):
    """The Strokes view shows each stroke in its shape's colour even with the marker setup
    (the robot still draws black); the Colour button switches it off."""
    ed.ev("S.cfg.ink = true; syncViewButtons()")                          # the marker setup
    assert ed.ev("!document.getElementById('inkcolor').hidden")
    sid = ed.ellipse((0.2, 0.3), (0.4, 0.6))
    ed.ev(f"shapeById('{sid}').color = [0.1, 0.5, 0.9]; changed()")
    ed.convert(sid)
    ed.pg.click('[data-view="strokes"]'); ed.wait_frames()
    cols = lambda: ed.ev(f"S.ui.shapeFrames[0].slice(0, 6).map(s => cssColor(s.color))")  # noqa: E731
    assert all(c != "#111" and c.startswith("rgb(") for c in cols())
    ed.pg.click("#inkcolor")
    assert cols() == ["#111"] * 6
    ed.pg.click("#inkcolor")
    assert all(c.startswith("rgb(") for c in cols())
