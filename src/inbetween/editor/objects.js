"use strict";
// ------------------------------------------------------- object view / stroke view ---
// Two views of the same animation (the stage bar's Objects | Strokes switch):
//   Objects  the animator works as in After Effects / ToonSquid: Bezier shapes (Pen G,
//            Ellipse / Rectangle Q) and recorded lines (Brush B). Editing a shape on any
//            frame keys it there (auto-key); frames between keys are tweened with the span's
//            ease or spacing chart. "Convert to strokes" makes brush strokes attached to the
//            shape (inbetween/shapes.py).
//   Strokes  the brush strokes on every frame, placed from the shapes (/api/shapes/frames),
//            plus strokes drawn directly.
// ONE Selection tool (V) works the same in both views, on shapes, generated strokes and drawn
// strokes: click selects (Shift adds / removes), drag from empty space draws the dashed
// rectangle (Alt: freehand lasso), drag moves, the box's 8 handles scale (Shift keeps
// proportions, Alt from the centre), the round handle under the box rotates (Shift: 15 degree
// steps), arrows nudge, double-click goes into the points: anchors with tangent handles on a
// shape (drag a handle; Alt breaks the pair; Alt+click a point toggles corner / smooth;
// double-click the outline adds a point; Delete removes), corner points on a drawn stroke.
// Esc or double-click on empty space comes back out.
//
// Layers: see renderLayerList. Document fields: layers [{id, name, visible, locked}] (front
// first), shapes [{id, layer, kind: "fill" | "line", keys: {frame: [[x, y], ...]}, hs: {frame:
// [[inx, iny, outx, outy], ...]} (tangent handles relative to their point; absent = corners),
// bind: {p, h} (the outline its strokes were made on), color, style, shrink, order}],
// shape_strokes {shape id: [stroke at rest, ...]}, stroke_offsets {stroke id: {dx, dy, da,
// scale}} (stroke edits, in the rest space: they deform with the shape).

S.ui.view = "objects";
S.ui.shapeSels = new Set();   // selected shape ids (object view)
S.ui.genSels = new Set();     // selected generated stroke ids (stroke view)
Object.defineProperty(S.ui, "shapeSel", { get() { return [...S.ui.shapeSels][0] || null; }, set(v) { S.ui.shapeSels = new Set(v ? [v] : []); } });
Object.defineProperty(S.ui, "genSel", { get() { return [...S.ui.genSels][0] || null; }, set(v) { S.ui.genSels = new Set(v ? [v] : []); } });
S.ui.pointMode = null;        // shape id whose points are being edited
S.ui.ptSel = new Set();       // selected point indices in pointMode
S.ui.strokePts = false;       // drawn stroke point editing (double-click a drawn stroke)
S.ui.shapeFrames = {};        // frame -> strokes placed from the shapes
S.ui.shapeFramesOk = false;
S.ui.shapeBusy = false;
const KAPPA = 0.5522847498, SEG = 8; // circle handle length; samples per curved segment

function ensureShapeFields(d) {
  d.shapes = d.shapes || []; d.shape_strokes = d.shape_strokes || {}; d.stroke_offsets = d.stroke_offsets || {};
  if (!d.layers || !d.layers.length) d.layers = [{ id: "L1", name: "Layer 1", visible: true, locked: false }];
  for (const sh of d.shapes) if (!sh.layer || !d.layers.some((l) => l.id === sh.layer)) sh.layer = d.layers[d.layers.length - 1].id;
  return d;
}
const layers = () => ensureShapeFields(S.doc).layers;
const layerById = (id) => layers().find((l) => l.id === id) || null;
function activeLayer() {
  let l = layerById(S.ui.layer);
  if (!l) { l = layers()[0]; S.ui.layer = l.id; }
  return l;
}
const layerOf = (sh) => layerById(sh.layer) || layers()[0];
const layerRank = (id) => layers().findIndex((l) => l.id === id); // 0 = front
const shapesBackToFront = () => [...shapes()].sort((a, b) => layerRank(b.layer) - layerRank(a.layer) || a.order - b.order);
const editable = (sh) => { const l = layerOf(sh); return l.visible && !l.locked; };
const shapes = () => ensureShapeFields(S.doc).shapes;
const shapeById = (id) => shapes().find((s) => s.id === id) || null;
const shapeKeys = (sh) => Object.keys(sh.keys).map(Number).sort((a, b) => a - b);
const rgbStr = (c, a = 1) => `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`;
const selShapes = () => shapes().filter((s) => S.ui.shapeSels.has(s.id) && editable(s));
function invalidateShapes() { S.ui.shapeFramesOk = false; if (S.ui.shapeBusy) S.ui.shapeDirty = true; } // placed again after a change

// ------------------------------------------------------------- geometry ---
const hsOf = (sh, k) => (sh.hs && sh.hs[k]) || sh.keys[k].map(() => [0, 0, 0, 0]);
const lerpArr = (A, B, t) => A.map((a, i) => a.map((v, j) => v + (B[i][j] - v) * t));
// ---- tween between two keys: the shape turns and travels as a body, the rest is blended ----
const TURN_MIN = 0.02; // radians; below this a span is a plain blend (exactly the straight tween)
const centroid = (P) => [P.reduce((t, q) => t + q[0], 0) / P.length, P.reduce((t, q) => t + q[1], 0) / P.length];
function turnBetween(A, B) { // the rotation (clockwise on screen, radians) that best takes key A onto key B
  const k = aspect(), ca = centroid(A), cb = centroid(B);
  let sn = 0, cs = 0;
  for (let i = 0; i < A.length; i++) {
    const ax = (A[i][0] - ca[0]) * k, ay = A[i][1] - ca[1], bx = (B[i][0] - cb[0]) * k, by = B[i][1] - cb[1];
    sn += ax * by - ay * bx; cs += ax * bx + ay * by;
  }
  const th = Math.atan2(sn, cs);
  return Math.abs(th) < TURN_MIN ? 0 : th;
}
const spanPath = (sh, a, b) => (sh.paths && sh.paths[`${a}-${b}`]) || null;
const spanSpin = (sh, a, b) => (sh.spins && sh.spins[`${a}-${b}`]) || 0;
const spanTurn = (sh, a, b) => turnBetween(sh.keys[a], sh.keys[b]) + 2 * Math.PI * spanSpin(sh, a, b); // total, radians
function tweenGeom(sh, a, b, t) {
  const A = sh.keys[a], B = sh.keys[b], HA = hsOf(sh, a), HB = hsOf(sh, b);
  const th = turnBetween(A, B), tot = th + 2 * Math.PI * spanSpin(sh, a, b), path = spanPath(sh, a, b);
  if (!tot && !path) return { p: lerpArr(A, B, t), h: lerpArr(HA, HB, t) };
  const k = aspect(), ca = centroid(A), cb = centroid(B);
  const c = path ? pointAt(fitPath(path, ca, cb), t) : [ca[0] + (cb[0] - ca[0]) * t, ca[1] + (cb[1] - ca[1]) * t];
  const c1 = Math.cos(-th), s1 = Math.sin(-th), c2 = Math.cos(tot * t), s2 = Math.sin(tot * t);
  const rot = (x, y, cs, sn) => [x * cs - y * sn, x * sn + y * cs];
  const blend = (ax, ay, bx, by) => { // key B turned back onto A, blended, then turned to where the body is now
    const [ux, uy] = rot(bx * k, by, c1, s1), lx = ax * k + (ux - ax * k) * t, ly = ay + (uy - ay) * t;
    const [x, y] = rot(lx, ly, c2, s2); return [x / k, y];
  };
  const p = A.map((q, i) => { const [x, y] = blend(q[0] - ca[0], q[1] - ca[1], B[i][0] - cb[0], B[i][1] - cb[1]); return [c[0] + x, c[1] + y]; });
  const h = HA.map((q, i) => [...blend(q[0], q[1], HB[i][0], HB[i][1]), ...blend(q[2], q[3], HB[i][2], HB[i][3])]);
  return { p, h };
}
// The shape at frame f: points p and handles h, its key or tweened between keys by the span's timing.
function shapeGeom(sh, f) {
  const ks = shapeKeys(sh), at = (k) => ({ p: sh.keys[k], h: hsOf(sh, k) });
  if (f <= ks[0]) return at(ks[0]);
  if (f >= ks[ks.length - 1]) return at(ks[ks.length - 1]);
  for (let j = 0; j < ks.length - 1; j++) {
    const a = ks[j], b = ks[j + 1];
    if (f >= a && f <= b) {
      if (f === a) return at(a);
      return tweenGeom(sh, a, b, easeFn(S.doc.timing[`${a}-${b}`])((f - a) / (b - a)));
    }
  }
  return at(ks[0]);
}
function shapeSpan(sh, f) { // the two keys around frame f (on a key: the span it starts; on the last key: the one it ends)
  const ks = shapeKeys(sh), n = ks.length;
  for (let j = 0; j < n - 1; j++) if (f >= ks[j] && f < ks[j + 1]) return [ks[j], ks[j + 1]];
  return n > 1 && f === ks[n - 1] ? [ks[n - 2], ks[n - 1]] : null;
}
const bodyMotion = (sh) => { const ks = shapeKeys(sh); return ks.some((a, j) => j < ks.length - 1 && (spanPath(sh, a, ks[j + 1]) || spanTurn(sh, a, ks[j + 1]))); };
const shapeAt = (sh, f) => shapeGeom(sh, f).p;
const closedShape = (sh) => sh.kind === "fill";
const anyHandle = (H) => H.some((h) => h.some((v) => Math.abs(v) > 1e-9));
const isCurved = (sh) => Object.values(sh.hs || {}).some(anyHandle) || !!(sh.bind && anyHandle(sh.bind.h));
function segsOf(p, h, closed) { // cubic segments [P0, C1, C2, P3]
  const n = closed ? p.length : p.length - 1, out = [];
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % p.length;
    out.push([p[i], [p[i][0] + h[i][2], p[i][1] + h[i][3]], [p[j][0] + h[j][0], p[j][1] + h[j][1]], p[j]]);
  }
  return out;
}
// The outline as a polyline. A Bezier point is linear in its control points, so tweening the
// flattened keys equals flattening the tweened shape: the server only ever sees polylines.
function flatten(p, h, closed, curved) {
  if (!curved) return p;
  const out = [];
  for (const s of segsOf(p, h, closed)) for (let j = 0; j < SEG; j++) out.push(cubicAt(s, j / SEG));
  if (!closed) out.push(p[p.length - 1]);
  return out;
}
function flatAt(sh, f) { const g = shapeGeom(sh, f); return flatten(g.p, g.h, closedShape(sh), isCurved(sh)); }
function setShapeKey(sh, f, pts, hs) {
  const r5 = (v) => +v.toFixed(5);
  hs = hs || shapeGeom(sh, f).h;
  const sp = sh.keys[f] ? null : shapeSpan(sh, f), split = sp && f > sp[0] && f < sp[1] && (spanPath(sh, ...sp) || spanSpin(sh, ...sp)) ? sp : null;
  let t = 0, tot = 0, halves = null;
  if (split) { // remember how far along the body was, before the key exists
    const [a, b] = split, path = spanPath(sh, a, b);
    t = easeFn(S.doc.timing[`${a}-${b}`])((f - a) / (b - a)); tot = spanTurn(sh, a, b);
    if (path) halves = splitPath(fitPath(path, centroid(sh.keys[a]), centroid(sh.keys[b])), t);
  }
  sh.keys[f] = pts.map((p) => [r5(p[0]), r5(p[1])]);
  sh.hs = sh.hs || {};
  if (anyHandle(hs) || isCurved(sh)) sh.hs[f] = hs.map((h) => h.map(r5)); else delete sh.hs[f];
  if (split) {
    const [a, b] = split, key = `${a}-${b}`, turns = (want, x, y) => Math.round((want - turnBetween(sh.keys[x], sh.keys[y])) / (2 * Math.PI));
    if (sh.paths) delete sh.paths[key];
    if (sh.spins) delete sh.spins[key];
    if (halves) { sh.paths[`${a}-${f}`] = halves[0].map((q) => q.map(r5)); sh.paths[`${f}-${b}`] = halves[1].map((q) => q.map(r5)); }
    const n1 = turns(tot * t, a, f), n2 = turns(tot * (1 - t), f, b);
    sh.spins = sh.spins || {};
    if (n1) sh.spins[`${a}-${f}`] = n1;
    if (n2) sh.spins[`${f}-${b}`] = n2;
  }
  invalidateShapes();
}
function shapePayload(sh) { // what the server gets: flattened keys and rest outline
  const curved = isCurved(sh), closed = closedShape(sh), keys = {}, ks = shapeKeys(sh);
  // The server blends neighbouring keys in a straight line. A shape that turns or follows a
  // path is sent frame by frame instead, so both sides agree exactly.
  if (bodyMotion(sh)) for (let f = ks[0]; f <= ks[ks.length - 1]; f++) keys[f] = flatAt(sh, f);
  else for (const k of ks) keys[k] = flatten(sh.keys[k], hsOf(sh, k), closed, curved);
  return { id: sh.id, kind: sh.kind, style: sh.style, shrink: sh.shrink, color: sh.color, order: sh.order,
           angle_deg: sh.angle_deg === undefined ? 30 : sh.angle_deg, spacing_mm: sh.spacing_mm || null,
           keys, bind: sh.bind ? flatten(sh.bind.p, sh.bind.h, closed, curved) : null };
}
function newShape(kind, pts, hs) {
  const L = activeLayer();
  if (!L.visible || L.locked) { toast(`${L.name} is ${L.locked ? "locked" : "hidden"}: pick another layer or ${L.locked ? "unlock" : "show"} it.`); renderAll(); return null; }
  pushUndo();
  const n = (S.doc.editor.next_shape || 1);
  S.doc.editor.next_shape = n + 1;
  const sh = { id: `sh${n}`, layer: L.id, kind, keys: {}, hs: {}, color: S.ui.shapeColor ? S.ui.shapeColor.slice() : kind === "fill" ? [0.9, 0.42, 0.12] : [0.12, 0.2, 0.45],
               style: "hatch", shrink: "auto", order: Math.max(-1, ...shapes().map((s) => s.order)) + 1 };
  setShapeKey(sh, S.ui.frame, pts, hs || pts.map(() => [0, 0, 0, 0]));
  shapes().push(sh);
  S.ui.shapeSels = new Set([sh.id]); S.ui.pointMode = null;
  changed(); renderAll();
  return sh;
}
function ellipseGeom(p0, p1) { // 4 anchors with circular tangent handles
  const cx = (p0[0] + p1[0]) / 2, cy = (p0[1] + p1[1]) / 2, rx = Math.abs(p1[0] - p0[0]) / 2, ry = Math.abs(p1[1] - p0[1]) / 2;
  const p = [], h = [];
  for (let i = 0; i < 4; i++) {
    const c = Math.cos((Math.PI / 2) * i), s = Math.sin((Math.PI / 2) * i), ox = -KAPPA * rx * s, oy = KAPPA * ry * c;
    p.push([cx + rx * c, cy + ry * s]); h.push([-ox, -oy, ox, oy]);
  }
  return { p, h };
}
const rectGeom = (p0, p1) => ({ p: [[p0[0], p0[1]], [p1[0], p0[1]], [p1[0], p1[1]], [p0[0], p1[1]]], h: [0, 1, 2, 3].map(() => [0, 0, 0, 0]) });
function thin(pts, maxN = 80) { // a recorded pen path, kept to at most maxN points
  if (pts.length <= maxN) return pts;
  const out = [];
  for (let i = 0; i < maxN; i++) out.push(pts[Math.round((i * (pts.length - 1)) / (maxN - 1))]);
  return out;
}
// ------------------------------------------------- topology (all keys) ---
function eachGeom(sh, fn) { // every key and the rest outline share one topology
  for (const k of shapeKeys(sh)) { const g = fn(sh.keys[k], hsOf(sh, k)); sh.keys[k] = g.p; sh.hs = sh.hs || {}; sh.hs[k] = g.h; }
  if (sh.bind) sh.bind = fn(sh.bind.p, sh.bind.h);
  if (!isCurved(sh)) sh.hs = {};
  invalidateShapes();
}
function splitGeom(p, h, i, t, closed) { // de Casteljau: a new point on segment i at t, the curve unchanged
  const j = (i + 1) % p.length, L = (a, b) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const P0 = p[i], P1 = [P0[0] + h[i][2], P0[1] + h[i][3]], P3 = p[j], P2 = [P3[0] + h[j][0], P3[1] + h[j][1]];
  const a = L(P0, P1), b = L(P1, P2), c = L(P2, P3), d = L(a, b), e = L(b, c), m = L(d, e);
  const np = p.map((q) => q.slice()), nh = h.map((q) => q.slice());
  nh[i][2] = a[0] - P0[0]; nh[i][3] = a[1] - P0[1];
  nh[j][0] = c[0] - P3[0]; nh[j][1] = c[1] - P3[1];
  np.splice(i + 1, 0, m); nh.splice(i + 1, 0, [d[0] - m[0], d[1] - m[1], e[0] - m[0], e[1] - m[1]]);
  return { p: np, h: nh };
}
function addPointAt(sh, x, y) { // on the outline nearest (x, y) screen; returns the new index or -1
  const g = shapeGeom(sh, S.ui.frame), segs = segsOf(g.p, g.h, closedShape(sh));
  let best = [12, -1, 0];
  segs.forEach((s, i) => { for (let k = 1; k < 24; k++) { const q = toScreen(cubicAt(s, k / 24)), d = Math.hypot(q[0] - x, q[1] - y); if (d < best[0]) best = [d, i, k / 24]; } });
  if (best[1] < 0) return -1;
  pushUndo();
  eachGeom(sh, (p, h) => splitGeom(p, h, best[1], best[2], closedShape(sh)));
  changed();
  return best[1] + 1;
}
function deletePoints(sh, idx) {
  const keep = sh.keys[shapeKeys(sh)[0]].length - idx.size;
  if (keep < (closedShape(sh) ? 3 : 2)) { deleteShapes([sh.id]); return; }
  pushUndo();
  eachGeom(sh, (p, h) => ({ p: p.filter((_, i) => !idx.has(i)), h: h.filter((_, i) => !idx.has(i)) }));
  S.ui.ptSel = new Set(); changed(); renderAll();
}

// ---------------------------------------------------------------- drawing ---
function traceGeom(g, closed) {
  ctx.beginPath();
  const p0 = toScreen(g.p[0]); ctx.moveTo(p0[0], p0[1]);
  for (const s of segsOf(g.p, g.h, closed)) { const [, c1, c2, d] = s.map(toScreen); ctx.bezierCurveTo(c1[0], c1[1], c2[0], c2[1], d[0], d[1]); }
  if (closed) ctx.closePath();
}
const SELC = "#1e78e6";
function boxOf(P) { let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity; for (const [x, y] of P) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); } return [x0, y0, x1, y1]; }
function boxHandles(b) { // 8 scale handles + the rotate handle under the box (as ToonSquid's transform tool)
  const [x0, y0, x1, y1] = b, mx = (x0 + x1) / 2, my = (y0 + y1) / 2, out = [];
  for (const [hx, hy] of [[-1, -1], [0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0]])
    out.push({ hx, hy, x: hx < 0 ? x0 : hx > 0 ? x1 : mx, y: hy < 0 ? y0 : hy > 0 ? y1 : my });
  out.push({ rot: true, x: mx, y: y1 + 26 });
  return out;
}
const hitBoxHandle = (b, x, y) => boxHandles(b).find((h) => Math.hypot(h.x - x, h.y - y) < (h.rot ? 9 : 7)) || null;
function drawBox(b) {
  const [x0, y0, x1, y1] = b;
  ctx.save(); ctx.strokeStyle = SELC; ctx.lineWidth = 1; ctx.setLineDash([]);
  ctx.strokeRect(x0 + 0.5, y0 + 0.5, x1 - x0, y1 - y0);
  ctx.beginPath(); ctx.moveTo((x0 + x1) / 2, y1); ctx.lineTo((x0 + x1) / 2, y1 + 26); ctx.stroke();
  for (const h of boxHandles(b)) {
    ctx.fillStyle = "#fff"; ctx.beginPath();
    if (h.rot) ctx.arc(h.x, h.y, 5, 0, 7); else ctx.rect(h.x - 4, h.y - 4, 8, 8);
    ctx.fill(); ctx.stroke();
  }
  ctx.restore();
}
function selectionBox() { // screen box of what the Selection tool has selected in this view
  const f = S.ui.frame;
  if (S.ui.view === "objects") {
    if (S.ui.pointMode) return null;
    const P = selShapes().flatMap((sh) => flatAt(sh, f).map(toScreen));
    return P.length ? boxOf(P) : null;
  }
  const P = genStrokes(f).filter((s) => S.ui.genSels.has(s.id)).flatMap((s) => strokeScreenPath(s));
  return P.length ? boxOf(P) : null;
}
function drawMarquee() {
  if (!drag || drag.kind !== "objmarq") return;
  ctx.save(); ctx.lineWidth = 1;
  const path = () => {
    ctx.beginPath();
    if (drag.lasso) { drag.lasso.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); ctx.closePath(); }
    else ctx.rect(Math.min(drag.x0, drag.x1) + 0.5, Math.min(drag.y0, drag.y1) + 0.5, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
  };
  path(); ctx.strokeStyle = "rgba(255,255,255,.9)"; ctx.stroke();
  path(); ctx.setLineDash([4, 3]); ctx.strokeStyle = "#222"; ctx.stroke();
  ctx.restore();
}
function drawShapeOnion(f) { // the key before (blue) and after (green) this frame, as outlines
  if (!S.ui.onion || S.ui.playing) return;
  ctx.save(); ctx.lineWidth = 1.2; ctx.setLineDash([5, 4]);
  for (const sh of shapesBackToFront()) {
    if (!layerOf(sh).visible) continue;
    const ks = shapeKeys(sh), prev = ks.filter((k) => k < f).pop(), next = ks.find((k) => k > f);
    for (const [k, col] of [[prev, "rgba(40,110,230,.75)"], [next, "rgba(30,160,80,.75)"]]) {
      if (k === undefined) continue;
      traceGeom({ p: sh.keys[k], h: hsOf(sh, k) }, closedShape(sh)); ctx.strokeStyle = col; ctx.stroke();
    }
  }
  ctx.restore();
}
function trailOf(sh) { // where the shape's centre is on every frame between its first and last key
  const ks = shapeKeys(sh), out = [];
  for (let f = ks[0]; f <= ks[ks.length - 1]; f++) out.push({ f, c: centroid(shapeAt(sh, f)), key: sh.keys[f] !== undefined });
  return out;
}
function drawTrails(f) { // as After Effects' motion path: a dot per frame (their spacing is the timing), squares on keys
  const sel = selShapes().filter((sh) => shapeKeys(sh).length > 1);
  if (!sel.length || sel.length > 8 || S.ui.playing) return;
  ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = "rgba(30,120,230,.8)";
  for (const sh of sel) {
    const T = trailOf(sh).map((q) => ({ ...q, s: toScreen(q.c) }));
    ctx.setLineDash([3, 3]); ctx.beginPath(); T.forEach((q, i) => (i ? ctx.lineTo(q.s[0], q.s[1]) : ctx.moveTo(q.s[0], q.s[1]))); ctx.stroke(); ctx.setLineDash([]);
    for (const q of T) {
      ctx.fillStyle = q.f === f ? "#1e78e6" : "#fff"; ctx.beginPath();
      if (q.key) ctx.rect(q.s[0] - 3, q.s[1] - 3, 6, 6); else ctx.arc(q.s[0], q.s[1], 2.2, 0, 7);
      ctx.fill(); ctx.stroke();
    }
  }
  ctx.restore();
}
function drawObjects(f) {
  drawShapeOnion(f);
  ctx.save(); ctx.lineJoin = "round"; ctx.lineCap = "round";
  for (const sh of shapesBackToFront()) {
    if (!layerOf(sh).visible) continue;
    const g = shapeGeom(sh, f), sel = S.ui.shapeSels.has(sh.id);
    traceGeom(g, closedShape(sh));
    if (sh.kind === "fill") { ctx.fillStyle = rgbStr(sh.color, 0.55); ctx.fill(); ctx.strokeStyle = rgbStr(sh.color, 1); ctx.lineWidth = 1.2; }
    else { ctx.strokeStyle = rgbStr(sh.color, 1); ctx.lineWidth = 2.2; }
    ctx.stroke();
    if (sel || S.ui.pointMode === sh.id) { traceGeom(g, closedShape(sh)); ctx.strokeStyle = SELC; ctx.lineWidth = 1; ctx.stroke(); }
  }
  const pm = shapeById(S.ui.pointMode);
  if (pm) { // anchors (square: filled when selected) and tangent handles (round)
    const g = shapeGeom(pm, f);
    ctx.lineWidth = 1; ctx.strokeStyle = SELC;
    g.p.forEach((p, i) => {
      const [x, y] = toScreen(p), on = S.ui.ptSel.has(i);
      if (on || anyHandle([g.h[i]])) for (const k of [0, 2]) {
        if (Math.abs(g.h[i][k]) + Math.abs(g.h[i][k + 1]) < 1e-9) continue;
        const [hx, hy] = toScreen([p[0] + g.h[i][k], p[1] + g.h[i][k + 1]]);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(hx, hy); ctx.stroke();
        ctx.fillStyle = on ? SELC : "#fff"; ctx.beginPath(); ctx.arc(hx, hy, 3.5, 0, 7); ctx.fill(); ctx.stroke();
      }
      ctx.fillStyle = on ? SELC : "#fff"; ctx.beginPath(); ctx.rect(x - 3.5, y - 3.5, 7, 7); ctx.fill(); ctx.stroke();
    });
  } else { const b = selectionBox(); if (b && S.ui.tool === "selection") drawBox(b); }
  if (drag && drag.kind === "objline") { ctx.beginPath(); drag.pts.forEach((p, i) => { const [x, y] = toScreen(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.strokeStyle = "#1e3a8a"; ctx.lineWidth = 2.2; ctx.stroke(); }
  if (drag && drag.kind === "objshape" && drag.g) { traceGeom(drag.g, true); ctx.strokeStyle = SELC; ctx.lineWidth = 1.5; ctx.stroke(); }
  ctx.restore();
  drawTrails(f);
  drawMarquee();
}
function genStrokes(f) { return S.ui.shapeFrames[f] || []; } // the last placement stays up while a new one is computed
function drawShapeStrokes(f) {
  if (!S.ui.shapeFramesOk) fetchShapeFrames();
  const sel = [];
  for (const s of genStrokes(f)) { drawStroke(s); if (S.ui.genSels.has(s.id)) sel.push(s); }
  for (const s of sel) drawSelection(s);
  const b = selectionBox(); if (b && tool() === "selection") drawBox(b);
  drawMarquee();
}
function drawShapeKeys() { // each layer's row: its shapes' keys (squares) and the span they animate over
  layers().forEach((L, r) => {
    const y = HEAD + ROW * (r + 1) + ROW / 2;
    if (L.id === S.ui.layer) { tctx.fillStyle = "rgba(74,163,255,.10)"; tctx.fillRect(0, y - ROW / 2, tl.width, ROW - 1); }
    for (const sh of shapes().filter((x) => x.layer === L.id)) {
      const ks = shapeKeys(sh), on = S.ui.shapeSels.has(sh.id), dim = !L.visible;
      if (ks.length > 1) { tctx.fillStyle = dim ? "#3a3f46" : "#3c5f88"; tctx.fillRect(ks[0] * CW + CW / 2, y - 1, (ks[ks.length - 1] - ks[0]) * CW, 2); }
      for (const k of ks) { tctx.fillStyle = dim ? "#555" : on ? "#4aa3ff" : "#2f6fb8"; tctx.fillRect(k * CW + CW / 2 - 3.5, y - 3.5, 7, 7); }
    }
  });
}
// The layer list beside the timeline rows.
function renderLayerList() {
  const box = $("tllayers");
  if (!box || box.querySelector("input:focus")) return; // don't rebuild under a rename
  const eye = (v) => v ? '<svg viewBox="0 0 24 24"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z" fill="none" stroke-width="1.6"/><circle cx="12" cy="12" r="3" fill="none" stroke-width="1.6"/></svg>'
    : '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 6.1A9.8 9.8 0 0 1 12 6c6 0 10 6 10 6a17 17 0 0 1-3.2 3.8M6.1 7.4C3.6 9.3 2 12 2 12s4 7 10 7c1.6 0 3-.4 4.3-1" fill="none" stroke-width="1.6"/></svg>';
  const lock = (v) => v ? '<svg viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="9" rx="1.5" fill="none" stroke-width="1.6"/><path d="M8 11V8a4 4 0 0 1 8 0v3" fill="none" stroke-width="1.6"/></svg>'
    : '<svg viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="9" rx="1.5" fill="none" stroke-width="1.6" opacity=".45"/><path d="M8 11V8a4 4 0 0 1 7.5-2" fill="none" stroke-width="1.6" opacity=".45"/></svg>';
  box.innerHTML = `<div class="tlhead"></div>
    <div class="layer strokesrow${S.ui.view === "strokes" ? " active" : ""}" title="Strokes drawn directly in the Strokes view (Brush, Pen, keyframes F6 / F7)">✎ Drawn strokes</div>` +
    layers().map((L) => `<div class="layer${L.id === S.ui.layer && S.ui.view === "objects" ? " active" : ""}${L.visible ? "" : " hidden"}" draggable="true" data-layer="${L.id}">
      <button class="lbtn" data-leye="${L.id}" title="${L.visible ? "Hide" : "Show"} layer">${eye(L.visible)}</button><button class="lbtn" data-llock="${L.id}" title="${L.locked ? "Unlock" : "Lock"} layer">${lock(L.locked)}</button><span class="lname" title="Double-click to rename; drag to reorder">${L.name.replace(/</g, "&lt;")}</span>
      ${layers().length > 1 && L.id === S.ui.layer ? `<button class="lbtn ldel" data-ldel="${L.id}" title="Delete layer (and its shapes; Ctrl+Z undoes)">✕</button>` : ""}</div>`).join("") +
    `<button class="addlayer" data-laddlayer title="New layer above the selected one">+ New Layer</button>`;
  box.querySelector(".strokesrow").addEventListener("click", () => setView("strokes"));
  box.querySelector("[data-laddlayer]").addEventListener("click", addLayer);
  box.querySelectorAll("[data-layer]").forEach((row) => {
    const id = row.dataset.layer;
    row.addEventListener("click", (e) => {
      if (e.target.closest(".lbtn") || (S.ui.layer === id && S.ui.view === "objects")) return; // already selected: keep the row (double-click renames)
      S.ui.layer = id; if (S.ui.view !== "objects") setView("objects"); else renderAll();
    });
    row.querySelector(".lname").addEventListener("dblclick", () => renameLayer(row, id));
    row.addEventListener("dragstart", (e) => { e.dataTransfer.setData("text/x-layer", id); e.dataTransfer.effectAllowed = "move"; });
    row.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("text/x-layer")) { e.preventDefault(); row.classList.add("dropover"); } });
    row.addEventListener("dragleave", () => row.classList.remove("dropover"));
    row.addEventListener("drop", (e) => { e.preventDefault(); e.stopPropagation(); row.classList.remove("dropover"); moveLayer(e.dataTransfer.getData("text/x-layer"), id); });
  });
  box.querySelectorAll("[data-leye]").forEach((b) => b.addEventListener("click", () => layerFlag(b.dataset.leye, "visible")));
  box.querySelectorAll("[data-llock]").forEach((b) => b.addEventListener("click", () => layerFlag(b.dataset.llock, "locked")));
  box.querySelectorAll("[data-ldel]").forEach((b) => b.addEventListener("click", () => deleteLayer(b.dataset.ldel)));
}
function addLayer() {
  pushUndo();
  const n = (S.doc.editor.next_layer || layers().length + 1);
  S.doc.editor.next_layer = n + 1;
  const L = { id: `L${n}`, name: `Layer ${n}`, visible: true, locked: false }, at = Math.max(0, layerRank(activeLayer().id));
  layers().splice(at, 0, L); // above the selected layer
  S.ui.layer = L.id; S.ui.shapeSel = null;
  if (S.ui.view !== "objects") S.ui.view = "objects";
  changed(); renderAll();
}
function deleteLayer(id) {
  if (layers().length < 2) return;
  pushUndo();
  const gone = shapes().filter((sh) => sh.layer === id);
  for (const sh of gone) { for (const st of S.doc.shape_strokes[sh.id] || []) delete S.doc.stroke_offsets[st.id]; delete S.doc.shape_strokes[sh.id]; }
  S.doc.shapes = shapes().filter((sh) => sh.layer !== id);
  const name = layerById(id).name;
  S.doc.layers = layers().filter((l) => l.id !== id);
  S.ui.layer = layers()[0].id; S.ui.shapeSel = null;
  invalidateShapes(); changed(); renderAll();
  toast(`Deleted ${name}${gone.length ? ` and its ${gone.length} shape${gone.length > 1 ? "s" : ""}` : ""} (Ctrl+Z undoes).`);
}
function layerFlag(id, key) {
  pushUndo();
  const L = layerById(id); L[key] = !L[key];
  if (key === "visible" || key === "locked") { const sel = shapeById(S.ui.shapeSel); if (sel && sel.layer === id && !editable(sel)) S.ui.shapeSel = null; }
  if (key === "visible") invalidateShapes();
  changed(); renderAll();
}
function moveLayer(id, ontoId) {
  if (!id || id === ontoId) return;
  pushUndo();
  const ls = layers(), from = ls.findIndex((l) => l.id === id), L = ls.splice(from, 1)[0];
  ls.splice(ls.findIndex((l) => l.id === ontoId) + (from <= ls.findIndex((l) => l.id === ontoId) ? 1 : 0), 0, L);
  invalidateShapes(); changed(); renderAll();
}
function renameLayer(row, id) {
  const span = row.querySelector(".lname"), L = layerById(id);
  const inp = document.createElement("input"); inp.className = "lrename"; inp.value = L.name;
  span.replaceWith(inp); inp.focus(); inp.select();
  let done = false;
  const finish = (keep) => {
    if (done) return; done = true;
    const v = inp.value.trim();
    if (keep && v && v !== L.name) { pushUndo(); L.name = v; changed(); }
    inp.blur(); renderAll();
  };
  inp.addEventListener("keydown", (e) => { e.stopPropagation(); if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); });
  inp.addEventListener("blur", () => finish(true));
}

// ---------------------------------------------------- stroke view frames ---
// Places the strokes on the shapes for every frame: the current frame first (shown at once),
// then the rest. Frames where no shape moves are placed once on the server.
async function fetchShapeFrames() {
  if (S.ui.shapeBusy) return;
  const made = shapes().filter((sh) => (S.doc.shape_strokes[sh.id] || []).length && layerOf(sh).visible);
  if (!made.length) { S.ui.shapeFrames = {}; S.ui.shapeFramesOk = true; renderAll(); return; }
  const hi = Math.max(lastFrame(), ...made.flatMap(shapeKeys)), cur = Math.min(S.ui.frame, hi);
  const all = Array.from({ length: hi + 1 }, (_, i) => i);
  const rank = Object.fromEntries(made.map((sh) => [sh.id, (layers().length - layerRank(sh.layer)) * 1e6 + sh.order * 1e3]));
  const payload = made.map(shapePayload), strokes = Object.fromEntries(made.map((sh) => [sh.id, S.doc.shape_strokes[sh.id]]));
  const ask = (frames) => api("/api/shapes/frames", { shapes: payload, shape_strokes: strokes, offsets: S.doc.stroke_offsets, timing: S.doc.timing, frames });
  const take = (res) => { // paint order: back layers first, then shape order, then the shape's own stroke order
    const out = {};
    for (const [f, v] of Object.entries(res.frames)) {
      const list = v.map((st) => ({ ...st, order: rank[st.id.split(".")[0]] + (st.order % 1000) }));
      out[+f] = list.sort((a, b) => a.order - b.order);
    }
    return out;
  };
  S.ui.shapeBusy = true; status("Placing strokes on the shapes…");
  try {
    S.ui.shapeFrames = { ...S.ui.shapeFrames, ...take(await ask([cur])) }; S.ui.shapeFramesOk = true; render();
    const rest = take(await ask(all));
    if (!S.ui.shapeDirty) S.ui.shapeFrames = rest;
    status("");
  } catch (e) { toast(`Could not place strokes: ${e.message}. If you just applied a patch, restart the editor server.`); S.ui.shapeFrames = {}; S.ui.shapeFramesOk = true; status(""); }
  finally {
    S.ui.shapeBusy = false;
    if (S.ui.shapeDirty) { S.ui.shapeDirty = false; S.ui.shapeFramesOk = false; } // changed meanwhile: place again
    renderAll();
  }
}
async function convertShape(sh) {
  toast(`Converting ${sh.id} to strokes…`);
  try {
    const g = shapeGeom(sh, S.ui.frame), bind = { p: g.p.map((q) => q.slice()), h: g.h.map((q) => q.slice()) };
    const res = await api("/api/shapes/convert", { shape: { ...shapePayload({ ...sh, bind }) }, order: sh.order + 1 });
    pushUndo();
    for (const st of S.doc.shape_strokes[sh.id] || []) delete S.doc.stroke_offsets[st.id];
    sh.bind = bind; // the outline the strokes were made on: every key, the first too, now moves them
    S.doc.shape_strokes[sh.id] = res.strokes;
    S.ui.genSels = new Set();
    invalidateShapes(); changed(); renderAll();
    toast(`${sh.id}: ${res.strokes.length} strokes. Switch to the Strokes view to see them.`);
  } catch (e) { toast(`Could not convert: ${e.message}. If you just applied a patch, restart the editor server.`); }
}

// ------------------------------------------------------- selection tool ---
const px2 = (q) => [q[0] * paperW(), q[1] * paperH()];
function polyTouches(P, closed, poly) { // screen polyline P touches polygon poly: a point inside, or edges crossing
  if (P.some((q) => pointInPolygon(q, poly))) return true;
  const n = closed ? P.length : P.length - 1;
  for (let i = 0; i < n; i++) for (let j = 0; j < poly.length; j++)
    if (segmentsCross(P[i], P[(i + 1) % P.length], poly[j], poly[(j + 1) % poly.length])) return true;
  return false;
}
function shapeHit(x, y) { // topmost editable shape under the pointer
  const f = S.ui.frame;
  for (const sh of shapesBackToFront().reverse()) {
    if (!editable(sh)) continue;
    const P = flatAt(sh, f).map(toScreen);
    if (closedShape(sh) ? pointInPolygon([x, y], P) || distToPath(x, y, P.concat([P[0]])) < 6 : distToPath(x, y, P) < 7) return sh;
  }
  return null;
}
const deepGeom = (g) => ({ p: g.p.map((q) => q.slice()), h: g.h.map((q) => q.slice()) });
const snapShapes = () => selShapes().map((sh) => ({ sh, g: deepGeom(shapeGeom(sh, S.ui.frame)) }));
const snapGen = () => genStrokes(S.ui.frame).filter((s) => S.ui.genSels.has(s.id)).map((s) => JSON.parse(JSON.stringify(s)));
function mapGeom(g, map) { // a screen-space map applied to anchors and their handles
  const P = (q) => { const m = map(toScreen(q)); return toProp(m[0], m[1]); };
  const p = g.p.map(P);
  const h = g.h.map((hh, i) => {
    const a = P([g.p[i][0] + hh[0], g.p[i][1] + hh[1]]), b = P([g.p[i][0] + hh[2], g.p[i][1] + hh[3]]);
    return [a[0] - p[i][0], a[1] - p[i][1], b[0] - p[i][0], b[1] - p[i][1]];
  });
  return { p, h };
}
// The transform a drag on a box handle asks for: a screen map, its turn and its mean scale.
function xformOf(d, x, y, e) {
  const [x0, y0, x1, y1] = d.b, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  if (d.h.rot) {
    let th = Math.atan2(y - cy, x - cx) - Math.atan2(d.y0 - cy, d.x0 - cx);
    if (e.shiftKey) th = Math.round(th / (Math.PI / 12)) * (Math.PI / 12);
    const c = Math.cos(th), s = Math.sin(th);
    return { th, k: 1, map: ([qx, qy]) => [cx + (qx - cx) * c - (qy - cy) * s, cy + (qx - cx) * s + (qy - cy) * c] };
  }
  const ax = e.altKey || !d.h.hx ? cx : d.h.hx > 0 ? x0 : x1, ay = e.altKey || !d.h.hy ? cy : d.h.hy > 0 ? y0 : y1;
  const ratio = (v, a, h0) => (Math.abs(h0 - a) < 1e-6 ? 1 : (v - a) / (h0 - a));
  let sx = d.h.hx ? ratio(x, ax, d.h.x) : 1, sy = d.h.hy ? ratio(y, ay, d.h.y) : 1;
  if (e.shiftKey) { const s = d.h.hx && d.h.hy ? (Math.abs(sx) > Math.abs(sy) ? sx : sy) : d.h.hx ? sx : sy; sx = sy = s; }
  const lim = (s) => (Math.abs(s) < 0.02 ? 0.02 * (s < 0 ? -1 : 1) : s);
  sx = lim(sx); sy = lim(sy);
  return { th: 0, k: Math.sqrt(Math.abs(sx * sy)), map: ([qx, qy]) => [ax + (qx - ax) * sx, ay + (qy - ay) * sy] };
}
// Similarity (scale k, turn th) taking a shape's rest outline to its outline at frame f: a
// stroke edit made on frame f is stored in the rest space, so it deforms with the shape.
function restSim(sh, f) {
  const closed = closedShape(sh), curved = isCurved(sh), k0 = shapeKeys(sh)[0];
  const A = (sh.bind ? flatten(sh.bind.p, sh.bind.h, closed, curved) : flatten(sh.keys[k0], hsOf(sh, k0), closed, curved)).map(px2);
  const B = flatAt(sh, f).map(px2), mean = (P) => P.reduce((t, q) => [t[0] + q[0] / P.length, t[1] + q[1] / P.length], [0, 0]);
  const ca = mean(A), cb = mean(B);
  let dot = 0, cross = 0, na = 0, nb = 0;
  A.forEach((a, i) => {
    const u = [a[0] - ca[0], a[1] - ca[1]], v = [B[i][0] - cb[0], B[i][1] - cb[1]];
    dot += u[0] * v[0] + u[1] * v[1]; cross += u[0] * v[1] - u[1] * v[0]; na += u[0] * u[0] + u[1] * u[1]; nb += v[0] * v[0] + v[1] * v[1];
  });
  return { k: na > 1e-12 ? Math.sqrt(nb / na) || 1 : 1, th: Math.atan2(cross, dot) };
}
function addOffset(id, dpx, th, k) { // dpx: move in screen px on the current frame
  const sh = shapeById(id.split(".")[0]), o = { dx: 0, dy: 0, da: 0, scale: 1, ...(S.doc.stroke_offsets[id] || {}) };
  const sim = sh ? restSim(sh, S.ui.frame) : { k: 1, th: 0 }, c = Math.cos(-sim.th), s = Math.sin(-sim.th), z = S.view.scale ? 1 : 1;
  const rx = (dpx[0] * c - dpx[1] * s) / sim.k, ry = (dpx[0] * s + dpx[1] * c) / sim.k;
  o.dx += rx / paperW() * z; o.dy += ry / paperH() * z; o.da += th; o.scale *= k;
  S.doc.stroke_offsets[id] = { dx: +o.dx.toFixed(6), dy: +o.dy.toFixed(6), da: +o.da.toFixed(5), scale: +o.scale.toFixed(5) };
}
function liveGen(orig, map, th, k) { // preview on the current frame while dragging generated strokes
  const cur = genStrokes(S.ui.frame);
  for (const o of orig) {
    const s = cur.find((g) => g.id === o.id); if (!s) continue;
    s.a = o.a - th; s.vertices = o.vertices.map((v) => [v[0] * k, v[1] * k]); s.xt = o.xt; s.yt = o.yt;
    const want = map(toScreen(center(o))), w = toProp(want[0], want[1]), now = center(s);
    s.xt += w[0] - now[0]; s.yt += w[1] - now[1];
  }
}
function commitGen(orig, map, th, k) {
  for (const o of orig) { const c0 = toScreen(center(o)), c1 = map(c0); addOffset(o.id, [c1[0] - c0[0], c1[1] - c0[1]], th, k); }
  invalidateShapes(); changed(); renderAll();
}
function startMarquee(e, x, y, mode) {
  if (!e.shiftKey) { if (mode === "points") S.ui.ptSel = new Set(); else if (mode === "shapes") S.ui.shapeSels = new Set(); else { S.ui.sel.clear(); S.ui.genSels = new Set(); } }
  drag = { kind: "objmarq", mode, x0: x, y0: y, x1: x, y1: y, lasso: e.altKey ? [[x, y]] : null,
           base: { pts: new Set(S.ui.ptSel), shapes: new Set(S.ui.shapeSels), sel: new Set(S.ui.sel), gen: new Set(S.ui.genSels) } };
  renderAll();
}
function marqueeSelect(d) {
  const f = S.ui.frame, rect = [[d.x0, d.y0], [d.x1, d.y0], [d.x1, d.y1], [d.x0, d.y1]];
  const poly = d.lasso ? d.lasso : rect, tiny = d.lasso ? d.lasso.length < 3 : Math.abs(d.x1 - d.x0) < 3 && Math.abs(d.y1 - d.y0) < 3;
  if (d.mode === "points") {
    const sh = shapeById(S.ui.pointMode), hit = tiny || !sh ? [] : shapeAt(sh, f).map((q, i) => (pointInPolygon(toScreen(q), poly) ? i : -1)).filter((i) => i >= 0);
    S.ui.ptSel = new Set([...d.base.pts, ...hit]);
  } else if (d.mode === "shapes") {
    const hit = tiny ? [] : shapes().filter((sh) => editable(sh) && polyTouches(flatAt(sh, f).map(toScreen), closedShape(sh), poly)).map((sh) => sh.id);
    S.ui.shapeSels = new Set([...d.base.shapes, ...hit]);
  } else {
    S.ui.sel = new Set([...d.base.sel, ...(tiny ? [] : strokesInPolygon(content(f).strokes, poly))]);
    S.ui.genSels = new Set([...d.base.gen, ...(tiny ? [] : strokesInPolygon(genStrokes(f), poly))]);
  }
}
function layerBlocked() {
  const L = activeLayer();
  if (L.visible && !L.locked) return false;
  toast(`${L.name} is ${L.locked ? "locked" : "hidden"}: pick another layer or ${L.locked ? "unlock" : "show"} it.`); return true;
}
// Returns true when the object / stroke view took the event.
function objectsPointerDown(e, x, y, t) {
  const f = S.ui.frame;
  if (t === "subselection") return false; // corner points of a drawn stroke (double-click)
  if (S.ui.view === "strokes") {
    if (t !== "selection") return false;
    const b = selectionBox(), h = b && hitBoxHandle(b, x, y);
    if (h) { drag = { kind: "objgenx", b, h, x0: x, y0: y, moved: false, orig: snapGen() }; return true; }
    const hit = hitStroke(x, y, genStrokes(f)), c = content(f);
    if (hit) {
      if (e.shiftKey) { S.ui.genSels.has(hit.id) ? S.ui.genSels.delete(hit.id) : S.ui.genSels.add(hit.id); }
      else if (!S.ui.genSels.has(hit.id)) { S.ui.genSels = new Set([hit.id]); S.ui.sel.clear(); }
      drag = { kind: "objgenmove", x0: x, y0: y, moved: false, orig: snapGen(), only: e.shiftKey ? null : hit.id };
      renderAll(); return true;
    }
    if (S.ui.sel.size) { const rh = rotateHandlePos(c.strokes.filter((s) => S.ui.sel.has(s.id))); if (Math.hypot(x - rh[0], y - rh[1]) < 9) return false; }
    if (hitStroke(x, y, c.strokes)) { if (!e.shiftKey) S.ui.genSels = new Set(); return false; } // drawn strokes: move / rotate as before
    startMarquee(e, x, y, "strokes"); return true;
  }
  if (t === "pipette") { pickColor(x, y); return true; }
  if (t === "pen") { if (!S.ui.bez && layerBlocked()) return true; bezPointerDown(x, y, e, "shape"); return true; }
  if (t === "brush") { if (layerBlocked()) return true; drag = { kind: "objline", pts: [toProp(x, y)] }; return true; }
  if (t === "ellipse" || t === "rect") { if (layerBlocked()) return true; drag = { kind: "objshape", shape: t, x0: x, y0: y, g: null }; return true; }
  if (t !== "selection") return false;
  const pm = shapeById(S.ui.pointMode);
  if (pm && editable(pm)) {
    const g = shapeGeom(pm, f);
    for (let i = 0; i < g.p.length; i++) for (const k of [0, 2]) { // tangent handles
      if (Math.abs(g.h[i][k]) + Math.abs(g.h[i][k + 1]) < 1e-9) continue;
      const q = toScreen([g.p[i][0] + g.h[i][k], g.p[i][1] + g.h[i][k + 1]]);
      if (Math.hypot(q[0] - x, q[1] - y) < 7) {
        const a = px2([g.h[i][0], g.h[i][1]]), o = px2([g.h[i][2], g.h[i][3]]);
        const split = Math.abs(a[0] * o[1] - a[1] * o[0]) > 0.02 * (Math.hypot(...a) * Math.hypot(...o) + 1e-9) || a[0] * o[0] + a[1] * o[1] > 0;
        drag = { kind: "objhandle", sh: pm, i, k, moved: false, split, g: deepGeom(g) }; return true;
      }
    }
    const i = g.p.findIndex((q) => { const s = toScreen(q); return Math.abs(s[0] - x) < 7 && Math.abs(s[1] - y) < 7; });
    if (i >= 0) {
      if (e.shiftKey) { S.ui.ptSel.has(i) ? S.ui.ptSel.delete(i) : S.ui.ptSel.add(i); } else if (!S.ui.ptSel.has(i)) S.ui.ptSel = new Set([i]);
      drag = { kind: "objpts", sh: pm, i, x0: x, y0: y, moved: false, alt: e.altKey, g: deepGeom(g), only: e.shiftKey || e.altKey ? null : i };
      renderAll(); return true;
    }
    startMarquee(e, x, y, "points"); return true;
  }
  S.ui.pointMode = null;
  const b = selectionBox(), h = b && hitBoxHandle(b, x, y);
  if (h) { drag = { kind: "objx", b, h, x0: x, y0: y, moved: false, orig: snapShapes() }; return true; }
  const hit = shapeHit(x, y);
  if (hit) {
    if (e.shiftKey) { S.ui.shapeSels.has(hit.id) ? S.ui.shapeSels.delete(hit.id) : S.ui.shapeSels.add(hit.id); }
    else if (!S.ui.shapeSels.has(hit.id)) S.ui.shapeSels = new Set([hit.id]);
    S.ui.layer = hit.layer; S.ui.sel.clear();
    drag = { kind: "objmove", x0: x, y0: y, moved: false, dup: e.altKey, orig: snapShapes(), only: e.shiftKey || e.altKey ? null : hit.id };
    renderAll(); return true;
  }
  if (hitStroke(x, y, content(f).strokes)) { S.ui.shapeSels = new Set(); return false; } // a drawn stroke under the pointer
  startMarquee(e, x, y, "shapes"); return true;
}
function firstMove(d, x, y) { // true once the pointer has really moved (then one undo step is taken)
  if (d.moved) return true;
  if (Math.hypot(x - d.x0, y - d.y0) < 2) return false;
  pushUndo(); d.moved = true; return true;
}
function objectsPointerMove(x, y, e) {
  const f = S.ui.frame, d = drag;
  if (d.kind === "objline") { const l = toScreen(d.pts[d.pts.length - 1]); if (Math.hypot(x - l[0], y - l[1]) > 2) d.pts.push(toProp(x, y)); render(); return; }
  if (d.kind === "objshape") {
    let w = x - d.x0, hgt = y - d.y0;
    if (e.shiftKey) { const m = Math.max(Math.abs(w), Math.abs(hgt)); w = m * (w < 0 ? -1 : 1); hgt = m * (hgt < 0 ? -1 : 1); } // circle / square
    const a = e.altKey ? [d.x0 - w, d.y0 - hgt] : [d.x0, d.y0], b = [d.x0 + w, d.y0 + hgt];                                  // Alt: from the centre
    d.g = Math.abs(w) > 3 && Math.abs(hgt) > 3 ? (d.shape === "ellipse" ? ellipseGeom : rectGeom)(toProp(Math.min(a[0], b[0]), Math.min(a[1], b[1])), toProp(Math.max(a[0], b[0]), Math.max(a[1], b[1]))) : null;
    render(); return;
  }
  if (d.kind === "objmarq") {
    d.x1 = x; d.y1 = y;
    if (d.lasso) { const l = d.lasso[d.lasso.length - 1]; if (Math.hypot(x - l[0], y - l[1]) > 3) d.lasso.push([x, y]); }
    marqueeSelect(d); render(); return;
  }
  if (!firstMove(d, x, y)) return;
  const shift = ([qx, qy]) => [qx + x - d.x0, qy + y - d.y0];
  if (d.kind === "objgenmove") { liveGen(d.orig, shift, 0, 1); render(); return; }
  if (d.kind === "objgenx") { const t = xformOf(d, x, y, e); d.t = t; liveGen(d.orig, t.map, t.th, t.k); render(); return; }
  if (d.kind === "objmove") {
    if (d.dup) { d.dup = false; d.orig = duplicateShapes(0, true).map((sh) => ({ sh, g: deepGeom(shapeGeom(sh, f)) })); } // Alt+drag: move a copy
    for (const o of d.orig) { const g = mapGeom(o.g, shift); setShapeKey(o.sh, f, g.p, g.h); }
    render(); return;
  }
  if (d.kind === "objx") { const t = xformOf(d, x, y, e); for (const o of d.orig) { const g = mapGeom(o.g, t.map); setShapeKey(o.sh, f, g.p, g.h); } render(); return; }
  const g = deepGeom(d.g), dp = [(x - d.x0) / paperW(), (y - d.y0) / paperH()];
  if (d.kind === "objpts") {
    if (d.alt) { // Alt+drag from a point pulls out a smooth pair of handles
      const q = toProp(x, y), o = [q[0] - g.p[d.i][0], q[1] - g.p[d.i][1]];
      g.h[d.i] = [-o[0], -o[1], o[0], o[1]];
    } else for (const i of S.ui.ptSel) { g.p[i][0] += dp[0]; g.p[i][1] += dp[1]; }
  } else if (d.kind === "objhandle") {
    const q = toProp(x, y), p = g.p[d.i], o = [q[0] - p[0], q[1] - p[1]], other = d.k === 0 ? 2 : 0;
    g.h[d.i][d.k] = o[0]; g.h[d.i][d.k + 1] = o[1];
    if (!(e.altKey || d.split)) { // keep the pair in line (the other side keeps its own length)
      const me = px2(o), len = Math.hypot(...me), ol = Math.hypot(...px2([g.h[d.i][other], g.h[d.i][other + 1]]));
      if (len > 1e-9 && ol > 1e-9) { g.h[d.i][other] = (-me[0] / len) * ol / paperW(); g.h[d.i][other + 1] = (-me[1] / len) * ol / paperH(); }
    }
  }
  setShapeKey(d.sh, f, g.p, g.h); render();
}
function smoothToggle(sh, i) { // Alt+click a point: corner <-> smooth (handles along the neighbours' chord)
  pushUndo();
  const f = S.ui.frame, g = deepGeom(shapeGeom(sh, f)), n = g.p.length, closed = closedShape(sh);
  if (anyHandle([g.h[i]])) g.h[i] = [0, 0, 0, 0];
  else {
    const a = closed || i > 0 ? px2(g.p[(i - 1 + n) % n]) : null, b = closed || i < n - 1 ? px2(g.p[(i + 1) % n]) : null, p = px2(g.p[i]);
    const u = a && b ? [b[0] - a[0], b[1] - a[1]] : b ? [b[0] - p[0], b[1] - p[1]] : [p[0] - a[0], p[1] - a[1]], L = Math.hypot(...u) || 1;
    const li = a ? Math.hypot(p[0] - a[0], p[1] - a[1]) / 3 : 0, lo = b ? Math.hypot(b[0] - p[0], b[1] - p[1]) / 3 : 0;
    g.h[i] = [(-u[0] / L) * li / paperW(), (-u[1] / L) * li / paperH(), (u[0] / L) * lo / paperW(), (u[1] / L) * lo / paperH()];
  }
  setShapeKey(sh, f, g.p, g.h); changed(); renderAll();
}
function objectsPointerUp(d, e) {
  if (d.kind === "objline") { if (d.pts.length >= 3) newShape("line", thin(d.pts)); else renderAll(); return; }
  if (d.kind === "objshape") { if (d.g) newShape("fill", d.g.p, d.g.h); else renderAll(); return; }
  if (d.kind === "objmarq") { renderAll(); return; }
  // a plain click on one of several selected things leaves just that one selected
  if (!d.moved && d.only !== null && d.only !== undefined) {
    if (d.kind === "objgenmove") S.ui.genSels = new Set([d.only]); else if (d.kind === "objpts") S.ui.ptSel = new Set([d.only]); else if (d.kind === "objmove") S.ui.shapeSels = new Set([d.only]);
  }
  if (d.kind === "objgenmove") { if (d.moved) commitGen(d.orig, ([qx, qy]) => [qx + d.x1 - d.x0, qy + d.y1 - d.y0], 0, 1); else renderAll(); return; }
  if (d.kind === "objgenx") { if (d.moved && d.t) commitGen(d.orig, d.t.map, d.t.th, d.t.k); return; }
  if (d.kind === "objpts" && !d.moved && d.alt) { smoothToggle(d.sh, d.i); return; }
  if (d.moved) changed();
  renderAll();
}
function objectsDblClick(x, y) { // into the points, a new point on the outline, or back out
  if (S.ui.tool !== "selection") return false;
  if (S.ui.view === "strokes") {
    const hit = hitStroke(x, y, content(S.ui.frame).strokes);
    if (hit) { S.ui.strokePts = true; S.ui.sel = new Set([hit.id]); S.ui.genSels = new Set(); renderAll(); return true; }
    if (S.ui.strokePts) { S.ui.strokePts = false; renderAll(); return true; }
    if (hitStroke(x, y, genStrokes(S.ui.frame))) toast("This stroke follows its shape. Drag it or use its box here; to change the outline, edit the shape's points in Objects.");
    return false;
  }
  const pm = shapeById(S.ui.pointMode);
  if (pm && editable(pm)) {
    const near = shapeAt(pm, S.ui.frame).some((q) => { const s = toScreen(q); return Math.hypot(s[0] - x, s[1] - y) < 8; });
    if (near) return true;
    const i = addPointAt(pm, x, y);
    if (i >= 0) { S.ui.ptSel = new Set([i]); renderAll(); return true; }
  }
  const hit = shapeHit(x, y);
  S.ui.pointMode = hit ? hit.id : null; S.ui.ptSel = new Set();
  if (hit) S.ui.shapeSels = new Set([hit.id]);
  renderAll(); return true;
}
function objectsHover(x, y) { // cursor for what a press here would do
  const t = tool();
  if (S.ui.view === "objects" && (t === "ellipse" || t === "rect" || t === "pen" || t === "brush" || t === "pipette")) return "crosshair";
  if (t !== "selection") return null;
  if (S.ui.view === "objects" && S.ui.pointMode) {
    const sh = shapeById(S.ui.pointMode); if (!sh) return null;
    const g = shapeGeom(sh, S.ui.frame);
    for (let i = 0; i < g.p.length; i++) {
      const s = toScreen(g.p[i]); if (Math.hypot(s[0] - x, s[1] - y) < 7) return "move";
      for (const k of [0, 2]) { const q = toScreen([g.p[i][0] + g.h[i][k], g.p[i][1] + g.h[i][k + 1]]); if ((g.h[i][k] || g.h[i][k + 1]) && Math.hypot(q[0] - x, q[1] - y) < 7) return "pointer"; }
    }
    return null;
  }
  const b = selectionBox(), h = b && hitBoxHandle(b, x, y);
  if (h) return h.rot ? "grab" : h.hx && h.hy ? (h.hx === h.hy ? "nwse-resize" : "nesw-resize") : h.hx ? "ew-resize" : "ns-resize";
  if (S.ui.view === "objects" ? shapeHit(x, y) : hitStroke(x, y, genStrokes(S.ui.frame))) return "move";
  return null;
}
function duplicateShapes(offsetPx = 12, quiet = false) {
  const made = [];
  for (const sh of selShapes()) {
    const n = (S.doc.editor.next_shape || 1); S.doc.editor.next_shape = n + 1;
    const c = JSON.parse(JSON.stringify(sh)); c.id = `sh${n}`; c.order = Math.max(...shapes().map((s) => s.order)) + 1; delete c.bind;
    for (const k of Object.keys(c.keys)) c.keys[k] = c.keys[k].map((q) => [q[0] + offsetPx / paperW(), q[1] + offsetPx / paperH()]);
    shapes().push(c); made.push(c);
  }
  S.ui.shapeSels = new Set(made.map((s) => s.id));
  if (!quiet) { changed(); renderAll(); }
  return made;
}
function deleteShapes(ids) {
  if (!ids.length) return;
  pushUndo();
  S.doc.shapes = shapes().filter((s) => !ids.includes(s.id));
  for (const id of ids) { for (const s of S.doc.shape_strokes[id] || []) delete S.doc.stroke_offsets[s.id]; delete S.doc.shape_strokes[id]; }
  S.ui.shapeSels = new Set(); S.ui.pointMode = null; S.ui.ptSel = new Set(); invalidateShapes(); changed(); renderAll();
}
const deleteShape = (id) => deleteShapes([id]);
function nudge(dx, dy) { // arrow keys: 1 px, Shift 10 px
  const f = S.ui.frame, shift = ([qx, qy]) => [qx + dx, qy + dy];
  if (S.ui.view === "strokes") {
    if (!S.ui.genSels.size) return false;
    pushUndo(); commitGen(snapGen(), shift, 0, 1); return true;
  }
  const pm = shapeById(S.ui.pointMode);
  if (pm && S.ui.ptSel.size) {
    pushUndo(); const g = deepGeom(shapeGeom(pm, f));
    for (const i of S.ui.ptSel) { g.p[i][0] += dx / paperW(); g.p[i][1] += dy / paperH(); }
    setShapeKey(pm, f, g.p, g.h); changed(); renderAll(); return true;
  }
  if (!selShapes().length) return false;
  pushUndo(); for (const o of snapShapes()) { const g = mapGeom(o.g, shift); setShapeKey(o.sh, f, g.p, g.h); }
  changed(); renderAll(); return true;
}
function tweakGen(th, k) { // [ ] turn, - = scale the selected generated strokes about their own centres
  if (!S.ui.genSels.size) return false;
  pushUndo(); for (const id of S.ui.genSels) addOffset(id, [0, 0], th, k);
  invalidateShapes(); changed(); renderAll(); return true;
}
function objectsKey(e) { // keys for the two views; true when handled
  const k = e.key, mod = e.ctrlKey || e.metaKey, objects = S.ui.view === "objects";
  if (S.ui.bez) return false; // a pen path in progress takes its own keys
  if (!mod && !e.altKey) {
    if (k === "q" || k === "Q") { e.preventDefault(); if (!objects) setView("objects"); setTool(S.ui.tool === "ellipse" ? "rect" : "ellipse"); return true; } // Q again: next shape
    const arrows = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[k];
    if (arrows && tool() === "selection") { const m = e.shiftKey ? 10 : 1; if (nudge(arrows[0] * m, arrows[1] * m)) { e.preventDefault(); return true; } }
  }
  if (k === "Escape") {
    if (objects && S.ui.pointMode) { S.ui.pointMode = null; S.ui.ptSel = new Set(); renderAll(); return true; }
    if (S.ui.strokePts) { S.ui.strokePts = false; renderAll(); return true; }
    S.ui.shapeSels = new Set(); S.ui.genSels = new Set(); return false; // and the usual deselect
  }
  if (objects) {
    const pm = shapeById(S.ui.pointMode);
    if (k === "Enter" && pm) { e.preventDefault(); S.ui.pointMode = null; renderAll(); return true; }
    if (k === "Delete" || k === "Backspace") {
      if (pm && S.ui.ptSel.size) { e.preventDefault(); deletePoints(pm, S.ui.ptSel); return true; }
      if (S.ui.shapeSels.size) { e.preventDefault(); deleteShapes([...S.ui.shapeSels]); return true; }
    }
    if (mod && (k === "a" || k === "A")) {
      e.preventDefault();
      if (pm) S.ui.ptSel = new Set(shapeAt(pm, S.ui.frame).map((_, i) => i)); else S.ui.shapeSels = new Set(shapes().filter(editable).map((s) => s.id));
      renderAll(); return true;
    }
    if (mod && (k === "d" || k === "D") && S.ui.shapeSels.size) { e.preventDefault(); pushUndo(); duplicateShapes(); return true; }
    return false;
  }
  if (mod && (k === "a" || k === "A")) { S.ui.genSels = new Set(genStrokes(S.ui.frame).map((s) => s.id)); return false; } // + the drawn strokes
  if (S.ui.genSels.size && !mod) {
    if (k === "]") return tweakGen(Math.PI / 36, 1);
    if (k === "[") return tweakGen(-Math.PI / 36, 1);
    if (k === "=" || k === "+") return tweakGen(0, 1.06);
    if (k === "-") return tweakGen(0, 1 / 1.06);
    if (k === "Delete" || k === "Backspace") { toast("These strokes belong to their shape. Delete the shape in Objects, or Convert again for a different mass."); return true; }
  }
  return false;
}
function objectsToolChanged() { S.ui.pointMode = null; S.ui.ptSel = new Set(); S.ui.strokePts = false; }
function setView(v) {
  S.ui.view = v; S.ui.pointMode = null; S.ui.ptSel = new Set(); S.ui.strokePts = false;
  if (S.ui.bez) S.ui.bez = null;
  if (v === "strokes" && ["ellipse", "rect"].includes(S.ui.tool)) S.ui.tool = "selection";
  renderAll();
}
function objectsHint() { // the line above the stage
  const t = S.ui.tool, f = S.ui.frame;
  if (S.ui.view === "objects") {
    if (t === "selection") return S.ui.pointMode ? "Points · drag a point or handle · Alt: break handle / corner-smooth · double-click outline: add · Del · Esc: done"
      : `Selection · click or drag a box (Alt: lasso) · handles scale, round handle rotates · double-click a shape for its points · editing on frame ${f + 1} keys it`;
    if (t === "pen") return "Pen · click: corner · drag: curve · click the first point to close (a fill) · Enter or double-click: finish open (a line) · Esc cancels";
    if (t === "ellipse" || t === "rect") return `${t === "ellipse" ? "Ellipse" : "Rectangle"} · drag · Shift: ${t === "ellipse" ? "circle" : "square"} · Alt: from the centre · Q: ${t === "ellipse" ? "rectangle" : "ellipse"}`;
    if (t === "brush") return "Brush · draw a line: it is recorded as one shape, and becomes robot strokes on Convert";
    if (t === "pipette") return "Eyedropper · click a shape: its colour goes to the selected shapes and to the next shapes you draw";
    if (t === "markup") return "Markup · start an arrow on a shape: it travels along it · a loop: it spins · double-click: write a note · ✓ approves";
  } else if (t === "selection") {
    if (S.ui.strokePts) return "Stroke points · drag a corner or its curve handle · Esc: done";
    return S.ui.genSels.size ? "Selection · drag to move · handles scale, round handle rotates · [ ] turn · - = scale · applies on every frame"
      : "Selection · click or drag a box (Alt: lasso) · double-click a drawn stroke for its points";
  }
  return "";
}

// ------------------------------------------------------------ properties ---
function objectProps() {
  if (S.ui.view === "strokes") {
    const sel = genStrokes(S.ui.frame).filter((s) => S.ui.genSels.has(s.id));
    if (!sel.length) {
      if (!shapes().length) return "";
      const n = Object.values(S.doc.shape_strokes).reduce((t, v) => t + v.length, 0);
      return `<div class="psec"><h4>Strokes view</h4><div class="pinfo">${n ? `The ${n} brush strokes made from your shapes, placed on every frame.
        Select and adjust them with the Selection tool; a change stays part of the mass and follows the shape on every frame. To animate, go back to <b>Objects</b>.` :
        "No shape has been converted yet: in <b>Objects</b>, select a shape and Convert to strokes."}
        ${S.ui.shapeBusy ? "<br>Placing strokes…" : ""}</div></div>`;
    }
    const edited = sel.filter((s) => S.doc.stroke_offsets[s.id]).length;
    return `<div class="psec"><h4>${sel.length === 1 ? `Stroke ${sel[0].id}` : `${sel.length} strokes`}</h4><div class="pinfo">Made from shape${new Set(sel.map((s) => s.id.split(".")[0])).size > 1 ? "s" : ""} <b>${[...new Set(sel.map((s) => s.id.split(".")[0]))].join(", ")}</b>.
      Drag to move, the box scales and rotates, [ ] turn, - = scale. The change follows the shape on every frame, and the shape can still be edited.</div>
      ${edited ? `<button class="pbtn" data-obj="resetgen">Undo my changes to ${sel.length === 1 ? "this stroke" : "these strokes"}</button>` : ""}</div>`;
  }
  if (S.ui.bez) return `<div class="psec"><h4>Pen</h4><div class="pinfo">Click for a corner, drag for a curve. Click the first point to close the shape (a fill); Enter or double-click finishes it open (a line). Backspace removes the last point; Esc cancels.</div></div>`;
  const sel = selShapes(), all = shapes();
  if (!sel.length) {
    const n = all.filter((s) => (S.doc.shape_strokes[s.id] || []).length).length;
    return `<div class="psec"><h4>Objects · ${activeLayer().name.replace(/</g, "&lt;")}</h4><div class="pinfo">Draw with the Pen (G), Ellipse / Rectangle (Q) or the Brush (B): it goes on the selected layer (timeline, left).
      Selection (V) moves, scales and rotates; double-click a shape to edit its points. Editing on another frame makes a key there; frames between keys are tweened.
      ${all.length ? `<br><b>${all.length}</b> shape${all.length > 1 ? "s" : ""}, ${n} converted to strokes.` : ""}</div>
      ${all.length ? `<button class="pbtn" data-obj="convertall">Convert all to strokes</button>` : ""}</div>`;
  }
  if (sel.length > 1) return `<div class="psec"><h4>${sel.length} shapes</h4><div class="pinfo">Drag to move them together; the box scales and rotates them; Ctrl+D duplicates; Delete removes.</div>
    <button class="pbtn" data-obj="convertsel">Convert to strokes</button><button class="pbtn" data-obj="delete">Delete shapes</button></div>`;
  const sh = sel[0], made = (S.doc.shape_strokes[sh.id] || []).length, ks = shapeKeys(sh);
  const hex = "#" + sh.color.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
  const opt = (v, cur, label) => `<option value="${v}" ${v === cur ? "selected" : ""}>${label}</option>`;
  return `<div class="psec"><h4>${sh.kind === "fill" ? "Fill" : "Line"} ${sh.id}</h4>
    <div class="pinfo">Keys on frame${ks.length > 1 ? "s" : ""} ${ks.map((k) => k + 1).join(", ")}${ks.length < 2 ? " (edit it on another frame to animate it)" : ""}.</div>
    <div class="prow"><label>Layer</label><select data-obj="layer">${layers().map((l) => opt(l.id, sh.layer, l.name)).join("")}</select></div>
    <div class="prow"><label>Color</label><input type="color" data-obj="color" value="${hex}"></div>
    ${motionProps(sh)}
    <button class="pbtn" data-obj="points">${S.ui.pointMode === sh.id ? "Done editing points" : "Edit points"}</button>
    ${sh.kind === "fill" ? `<div class="prow"><label>Strokes</label><select data-obj="style">${opt("hatch", sh.style, "Hatching")}${opt("contour", sh.style, "Contour rings")}${opt("dabs", sh.style, "Dabs")}</select></div>
    <div class="prow"><label>When it shrinks</label><select data-obj="shrink">${opt("auto", sh.shrink, "Automatic")}${opt("shrink", sh.shrink, "Strokes shrink")}${opt("drop", sh.shrink, "Strokes drop out")}</select></div>
    <div class="pinfo">Automatic: hatching and rings shrink (a missing stroke would leave a stripe); dabs drop out.</div>
    ${sh.style === "hatch" ? `<div class="prow"><label>Hatch angle</label><input type="range" data-obj="angle" min="-90" max="90" step="5" value="${sh.angle_deg === undefined ? 30 : sh.angle_deg}"><span class="pval">${sh.angle_deg === undefined ? 30 : sh.angle_deg}°</span></div>` : ""}
    <div class="prow"><label>Spacing</label><input type="range" data-obj="spacing" min="0" max="12" step="0.5" value="${sh.spacing_mm || 0}"><span class="pval">${sh.spacing_mm ? sh.spacing_mm + " mm" : "brush width"}</span></div>` : `<div class="pinfo">The line becomes robot strokes split where one stroke can't follow it; each stays on its stretch of the line.</div>`}
    <button class="pbtn" data-obj="convert">${made ? "Convert again" : "Convert to strokes"}</button>
    ${made ? `<div class="pinfo">${made} strokes. They follow every edit of this shape; Convert again only for a new stroke style (it discards stroke edits).</div>` : ""}
    <button class="pbtn" data-obj="delete">Delete shape</button></div>`;
}
function bindObjects(body) {
  const q = (s) => body.querySelector(`[data-obj="${s}"]`), sh = selShapes()[0];
  const on = (s, ev, fn) => { const el = q(s); if (el) el.addEventListener(ev, fn); };
  on("convertall", "click", async () => { for (const s of shapes()) await convertShape(s); });
  on("convertsel", "click", async () => { for (const s of selShapes()) await convertShape(s); });
  on("convert", "click", () => sh && convertShape(sh));
  on("delete", "click", () => deleteShapes([...S.ui.shapeSels]));
  on("points", "click", () => { S.ui.pointMode = S.ui.pointMode === sh.id ? null : sh.id; S.ui.ptSel = new Set(); if (S.ui.tool !== "selection") setTool("selection"); else renderAll(); });
  on("resetgen", "click", () => { pushUndo(); for (const id of S.ui.genSels) delete S.doc.stroke_offsets[id]; invalidateShapes(); changed(); renderAll(); });
  on("layer", "change", (e) => { pushUndo(); sh.layer = e.target.value; S.ui.layer = sh.layer; invalidateShapes(); changed(); renderAll(); });
  on("color", "input", (e) => { const h = e.target.value; sh.color = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); invalidateShapes(); changed(); });
  on("style", "change", (e) => { pushUndo(); sh.style = e.target.value; changed(); renderAll(); toast("Convert again to use the new stroke style."); });
  const restyle = (key, v, label) => { sh[key] = v; changed(); const el = q(key === "angle_deg" ? "angle" : "spacing").nextElementSibling; if (el) el.textContent = label; };
  on("angle", "input", (e) => restyle("angle_deg", +e.target.value, `${e.target.value}°`));
  on("spacing", "input", (e) => restyle("spacing_mm", +e.target.value || null, +e.target.value ? `${e.target.value} mm` : "brush width"));
  for (const k of ["angle", "spacing"]) { on(k, "pointerdown", () => pushUndo()); on(k, "change", () => { if ((S.doc.shape_strokes[sh.id] || []).length) convertShape(sh); }); }
  on("turns", "change", (e) => {
    const sp = shapeSpan(sh, S.ui.frame); if (!sp) return;
    pushUndo(); sh.spins = sh.spins || {};
    const n = Math.round(+e.target.value || 0);
    if (n) sh.spins[`${sp[0]}-${sp[1]}`] = n; else delete sh.spins[`${sp[0]}-${sp[1]}`];
    invalidateShapes(); changed(); renderAll();
  });
  on("straight", "click", () => { const sp = shapeSpan(sh, S.ui.frame); pushUndo(); delete sh.paths[`${sp[0]}-${sp[1]}`]; invalidateShapes(); changed(); renderAll(); });
  on("shrink", "change", (e) => { pushUndo(); sh.shrink = e.target.value; invalidateShapes(); changed(); renderAll(); });
}
function syncViewButtons() {
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === S.ui.view));
  $("inkcolor").classList.toggle("on", !!S.ui.inkColor); $("inkcolor").hidden = !S.cfg.ink; // with paint the colours always show
  document.querySelectorAll('.tool[data-tool="ellipse"], .tool[data-tool="rect"], .tool[data-tool="pipette"]').forEach((b) => { b.hidden = S.ui.view !== "objects"; });
  document.querySelectorAll('.tool[data-tool="motion"], .tool[data-tool="link"]').forEach((b) => { b.hidden = S.ui.view !== "strokes"; });
}
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("inkcolor").addEventListener("click", () => { S.ui.inkColor = !S.ui.inkColor; syncViewButtons(); renderAll(); });

// ------------------------------------------------ motion of a shape's span ---
function motionProps(sh) { // the span around this frame: extra turns and the travel path, as numbers the animator can set
  const sp = shapeSpan(sh, S.ui.frame);
  if (!sp) return "";
  const [a, b] = sp, deg = Math.round((spanTurn(sh, a, b) * 180) / Math.PI), path = spanPath(sh, a, b);
  return `<div class="prow"><label title="Whole extra turns between these two keys; negative: counterclockwise">Turns ${a + 1} → ${b + 1}</label><input type="number" data-obj="turns" step="1" min="-20" max="20" value="${spanSpin(sh, a, b)}" style="width:56px"></div>
    <div class="pinfo">${deg ? `Turns ${Math.abs(deg)}° ${deg > 0 ? "clockwise" : "counterclockwise"} in all` : "Does not turn"}; ${path ? "travels along a drawn path" : "travels straight"}.</div>
    ${path ? `<button class="pbtn" data-obj="straight">Straight path</button>` : ""}`;
}
// ------------------------------------------------------------ eyedropper ---
function pickColor(x, y) {
  const hit = shapeHit(x, y);
  if (!hit) return toast("Eyedropper: click a shape to take its colour.");
  const c = hit.color.slice(), sel = selShapes().filter((sh) => sh.id !== hit.id);
  S.ui.shapeColor = c;
  if (sel.length) { pushUndo(); for (const sh of sel) sh.color = c.slice(); invalidateShapes(); changed(); }
  toast(sel.length ? `Colour of ${hit.id} applied to ${sel.length} shape${sel.length > 1 ? "s" : ""}.` : `New shapes use the colour of ${hit.id}.`);
  renderAll();
}
// --------------------------------------------------- Markup on shapes ---
// As on drawn strokes, but one key is enough: an arrow that starts on a shape says where it
// travels, and where the arrow ends is where the shape is on the span's last frame.
S.ui.autoKeys = new Set(); // "shape:frame" keys that Markup made, so a later arrow may still move them
function objSpan(f) { // the frames Markup plans over for the selected shape
  const sh = selShapes()[0];
  if (!sh) return null;
  const ks = shapeKeys(sh), last = ks[ks.length - 1];
  const sp = shapeSpan(sh, Math.max(f, ks[0]));
  if (sp) return sp;
  if (f > last) return [last, f];
  return [last, lastFrame() > last ? lastFrame() : last + 12];
}
function markShape(pts) { // the shape a mark is about: under its start, else the one nearest to it
  const [sx, sy] = toScreen(pts[0]), hit = shapeHit(sx, sy);
  if (hit) return hit;
  if (selShapes().length) return selShapes()[0];
  const c = centroid(pts), k = aspect();
  let best = null, bd = Infinity;
  for (const sh of shapes().filter(editable)) { const q = centroid(shapeAt(sh, S.ui.frame)), d = Math.hypot((q[0] - c[0]) * k, q[1] - c[1]); if (d < bd) { bd = d; best = sh; } }
  return best;
}
function objMarkDone(pts) { // a mark was drawn in the Objects view
  const sh = markShape(pts);
  if (!sh) return toast("Markup: draw a shape first, then start the arrow on it.");
  if (!S.ui.shapeSels.has(sh.id)) S.ui.shapeSels = new Set([sh.id]);
  const sp = objSpan(S.ui.frame);
  S.ui.marks.push({ span: `${sp[0]}-${sp[1]}`, pts }); planMotion();
}
const markEnds = (pts) => [pts[pts.length - 1][0] - pts[0][0], pts[pts.length - 1][1] - pts[0][1]];
function planEnds(P, points) { // where the planned path starts and ends: the shape's centre on the two frames
  const sh = shapeById(P.ids[0]), A = centroid(shapeAt(sh, P.a));
  if (sh.keys[P.b] && !S.ui.autoKeys.has(`${sh.id}:${P.b}`)) return [A, centroid(sh.keys[P.b])];
  const d = markEnds(points); return [A, [A[0] + d[0], A[1] + d[1]]];
}
function objUnitsToPlan(a, b, res, items) {
  const sel = selShapes();
  if (!sel.length) return { a, b, obj: true, ids: [], items: [], ambiguous: res.ambiguous, source: res.source, error: "No shape: select one, or start the arrow on it." };
  const open = sel.some((sh) => !sh.keys[b] || S.ui.autoKeys.has(`${sh.id}:${b}`));
  for (const it of items) if (it.kind === "path") it.why = it.why.replace(/; bent so .*$/, open ? `; it ends where the arrow ends, on frame ${b + 1}` : `; bent so it ends on the key on frame ${b + 1}`);
  return { a, b, obj: true, open, ids: sel.map((sh) => sh.id), how: sel.length > 1 ? "the selected shapes" : `shape ${sel[0].id}`, items,
           units: res.units, ambiguous: res.ambiguous, source: res.source, model: res.model };
}
function approveObjItems(P, todo) {
  pushUndo();
  const span = `${P.a}-${P.b}`, r5 = (v) => +v.toFixed(5), arrow = todo.find((it) => it.kind === "path");
  for (const id of P.ids) {
    const sh = shapeById(id); if (!sh) continue;
    const tag = `${id}:${P.b}`, g = shapeGeom(sh, P.a), A = centroid(g.p);
    if (!sh.keys[P.b]) { setShapeKey(sh, P.b, g.p, g.h); S.ui.autoKeys.add(tag); } // it ends here; an arrow says where
    if (arrow && S.ui.autoKeys.has(tag)) {
      const d = markEnds(arrow.points), B = centroid(sh.keys[P.b]), mv = [A[0] + d[0] - B[0], A[1] + d[1] - B[1]];
      setShapeKey(sh, P.b, sh.keys[P.b].map((q) => [q[0] + mv[0], q[1] + mv[1]]), hsOf(sh, P.b));
    }
    for (const it of todo) {
      if (it.kind === "path") { sh.paths = sh.paths || {}; sh.paths[span] = it.points.map((q) => q.map(r5)); }
      if (it.kind === "spin") { sh.spins = sh.spins || {}; sh.spins[span] = it.turns; }
    }
  }
  for (const it of todo) {
    if (it.kind === "timing") {
      const n = P.b - P.a, fn = SPACING_PRESETS.find((q) => q[0] === it.preset)[2];
      if (it.preset === "even") delete S.doc.timing[span];
      else { const us = []; for (let i = 1; i < n; i++) us.push(fn(n, i)); setSpacing(P.a, P.b, us); }
    }
    it.state = "approved"; S.ui.approvedSig.add(itemSig(it));
  }
  grow(P.b); invalidateShapes(); changed(); renderAll();
  toast(`Approved ${todo.length} item${todo.length > 1 ? "s" : ""}. Press Enter to play it.`);
}
