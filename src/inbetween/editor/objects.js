"use strict";
// ------------------------------------------------------- object view / stroke view ---
// Two views of the same animation (the stage bar's Objects | Strokes switch):
//   Objects  the animator works as in ToonSquid / After Effects: filled shapes (Ellipse E,
//            Polygon G) and lines (Brush B records the pen path), moved or reshaped point by
//            point with Selection (V). Editing a shape on any frame makes that frame a key of
//            the shape (auto-key); frames between its keys are tweened, using the span's ease
//            or spacing chart. "Convert to strokes" turns a shape into brush strokes attached
//            to it (inbetween/shapes.py).
//   Strokes  the brush strokes on every frame, placed from the shapes (/api/shapes/frames).
//            Dragging one of them, or [ ] to turn it, - = to scale it, stores an offset for that
//            stroke that applies on every frame.
// Document fields: shapes [{id, kind: "fill" | "line", keys: {frame: [[x, y], ...]}, color,
// style, shrink, order}], shape_strokes {shape id: [stroke at the shape's first key, ...]},
// stroke_offsets {stroke id: {dx, dy, da, scale}}.

S.ui.view = "objects";
S.ui.shapeSel = null;      // selected shape id (object view)
S.ui.genSel = null;        // selected generated stroke id (stroke view)
S.ui.polyDraft = null;     // polygon being clicked out: [[x, y], ...]
S.ui.shapeFrames = {};     // frame -> strokes placed from the shapes
S.ui.shapeFramesOk = false;
S.ui.shapeBusy = false;

function ensureShapeFields(d) {
  d.shapes = d.shapes || []; d.shape_strokes = d.shape_strokes || {}; d.stroke_offsets = d.stroke_offsets || {};
  return d;
}
const shapes = () => ensureShapeFields(S.doc).shapes;
const shapeById = (id) => shapes().find((s) => s.id === id) || null;
const shapeKeys = (sh) => Object.keys(sh.keys).map(Number).sort((a, b) => a - b);
const rgbStr = (c, a = 1) => `rgba(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)},${a})`;
function invalidateShapes() { S.ui.shapeFramesOk = false; }

// The shape's points at frame f: its key, or tweened between keys by the span's timing.
function shapeAt(sh, f) {
  const ks = shapeKeys(sh);
  if (f <= ks[0]) return sh.keys[ks[0]];
  if (f >= ks[ks.length - 1]) return sh.keys[ks[ks.length - 1]];
  for (let j = 0; j < ks.length - 1; j++) {
    const a = ks[j], b = ks[j + 1];
    if (f >= a && f <= b) {
      const t = easeFn(S.doc.timing[`${a}-${b}`])((f - a) / (b - a)), A = sh.keys[a], B = sh.keys[b];
      return A.map((p, i) => [p[0] + (B[i][0] - p[0]) * t, p[1] + (B[i][1] - p[1]) * t]);
    }
  }
  return sh.keys[ks[0]];
}
function setShapeKey(sh, f, pts) {
  sh.keys[f] = pts.map((p) => [+p[0].toFixed(5), +p[1].toFixed(5)]);
  invalidateShapes();
}
function newShape(kind, pts) {
  pushUndo();
  const n = (S.doc.editor.next_shape || 1);
  S.doc.editor.next_shape = n + 1;
  const sh = { id: `sh${n}`, kind, keys: {}, color: kind === "fill" ? [0.9, 0.42, 0.12] : [0.12, 0.2, 0.45],
               style: "hatch", shrink: "auto", order: shapes().length };
  setShapeKey(sh, S.ui.frame, pts);
  shapes().push(sh);
  S.ui.shapeSel = sh.id;
  changed(); renderAll();
}
function ellipsePts(p0, p1, n = 24) {
  const cx = (p0[0] + p1[0]) / 2, cy = (p0[1] + p1[1]) / 2, rx = Math.abs(p1[0] - p0[0]) / 2, ry = Math.abs(p1[1] - p0[1]) / 2;
  return Array.from({ length: n }, (_, i) => [cx + rx * Math.cos((2 * Math.PI * i) / n), cy + ry * Math.sin((2 * Math.PI * i) / n)]);
}
function thin(pts, maxN = 80) { // a recorded pen path, kept to at most maxN points
  if (pts.length <= maxN) return pts;
  const out = [];
  for (let i = 0; i < maxN; i++) out.push(pts[Math.round((i * (pts.length - 1)) / (maxN - 1))]);
  return out;
}

// ---------------------------------------------------------------- drawing ---
function tracePts(pts, closed) {
  ctx.beginPath();
  pts.forEach((p, i) => { const [x, y] = toScreen(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  if (closed) ctx.closePath();
}
function drawObjects(f) {
  ctx.save(); ctx.lineJoin = "round"; ctx.lineCap = "round";
  for (const sh of [...shapes()].sort((a, b) => a.order - b.order)) {
    const pts = shapeAt(sh, f), sel = sh.id === S.ui.shapeSel;
    if (sh.kind === "fill") {
      tracePts(pts, true); ctx.fillStyle = rgbStr(sh.color, 0.55); ctx.fill();
      ctx.strokeStyle = rgbStr(sh.color, 1); ctx.lineWidth = sel ? 2 : 1.2; ctx.stroke();
    } else {
      tracePts(pts, false); ctx.strokeStyle = rgbStr(sh.color, 1); ctx.lineWidth = sel ? 3 : 2.2; ctx.stroke();
    }
    if (sel) { // its points; filled on the shape's keys, hollow where it is tweened
      const onKey = sh.keys[f] !== undefined;
      ctx.strokeStyle = "#1e78e6"; ctx.fillStyle = onKey ? "#1e78e6" : "#fff"; ctx.lineWidth = 1;
      for (const p of pts) { const [x, y] = toScreen(p); ctx.beginPath(); ctx.rect(x - 3, y - 3, 6, 6); ctx.fill(); ctx.stroke(); }
    }
  }
  if (S.ui.polyDraft) {
    const P = S.ui.polyDraft.concat(lastPointer ? [toProp(lastPointer[0], lastPointer[1])] : []);
    tracePts(P, false); ctx.strokeStyle = "#1e78e6"; ctx.lineWidth = 1.5; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]);
    for (const p of S.ui.polyDraft) { const [x, y] = toScreen(p); ctx.fillStyle = "#1e78e6"; ctx.fillRect(x - 3, y - 3, 6, 6); }
  }
  if (drag && drag.kind === "objline") { tracePts(drag.pts, false); ctx.strokeStyle = "#1e3a8a"; ctx.lineWidth = 2.2; ctx.stroke(); }
  if (drag && drag.kind === "objellipse") { tracePts(ellipsePts(drag.p0, drag.p1), true); ctx.strokeStyle = "#1e78e6"; ctx.lineWidth = 1.5; ctx.stroke(); }
  ctx.restore();
}
function genStrokes(f) { return (S.ui.shapeFramesOk && S.ui.shapeFrames[f]) || []; }
function drawShapeStrokes(f) {
  if (!S.ui.shapeFramesOk) fetchShapeFrames();
  for (const s of genStrokes(f)) drawStroke(s);
  const g = genStrokes(f).find((s) => s.id === S.ui.genSel);
  if (g) drawSelection(g);
}
function drawShapeKeys() { // shape keys in the timeline: small blue squares along the top of the row
  for (const sh of shapes()) for (const k of shapeKeys(sh)) {
    const x = k * CW + CW / 2, y = HEAD + 6, on = sh.id === S.ui.shapeSel;
    tctx.fillStyle = on ? "#4aa3ff" : "#2f6fb8";
    tctx.fillRect(x - 3, y - 3, 6, 6);
  }
}

// ---------------------------------------------------- stroke view frames ---
async function fetchShapeFrames() {
  if (S.ui.shapeBusy) return;
  const made = shapes().filter((sh) => (S.doc.shape_strokes[sh.id] || []).length);
  if (!made.length) { S.ui.shapeFrames = {}; S.ui.shapeFramesOk = true; return; }
  const hi = Math.max(lastFrame(), ...made.flatMap(shapeKeys)), frames = Array.from({ length: hi + 1 }, (_, i) => i);
  S.ui.shapeBusy = true; status("Placing strokes on the shapes…");
  try {
    const res = await api("/api/shapes/frames", { shapes: made, shape_strokes: S.doc.shape_strokes,
      offsets: S.doc.stroke_offsets, timing: S.doc.timing, frames });
    S.ui.shapeFrames = Object.fromEntries(Object.entries(res.frames).map(([f, v]) => [+f, v]));
    S.ui.shapeFramesOk = true; status("");
  } catch (e) { toast(`Could not place strokes: ${e.message}`); S.ui.shapeFramesOk = true; S.ui.shapeFrames = {}; }
  finally { S.ui.shapeBusy = false; render(); }
}
async function convertShape(sh) {
  toast(`Converting ${sh.id} to strokes…`);
  try {
    const res = await api("/api/shapes/convert", { shape: sh, order: sh.order + 1 });
    pushUndo();
    S.doc.shape_strokes[sh.id] = res.strokes;
    sh.converted_from = JSON.stringify(sh.keys[shapeKeys(sh)[0]]);
    invalidateShapes(); changed(); renderAll();
    toast(`${sh.id}: ${res.strokes.length} strokes. Switch to the Strokes view to see them.`);
  } catch (e) { toast(`Could not convert: ${e.message}`); }
}

// ----------------------------------------------------------------- input ---
function shapeHit(x, y) {
  const f = S.ui.frame, sel = shapeById(S.ui.shapeSel);
  if (sel) {
    const pts = shapeAt(sel, f);
    for (let i = 0; i < pts.length; i++) { const [sx, sy] = toScreen(pts[i]); if (Math.hypot(sx - x, sy - y) < 7) return { sh: sel, i }; }
  }
  for (const sh of [...shapes()].sort((a, b) => b.order - a.order)) {
    const P = shapeAt(sh, f).map(toScreen);
    if (sh.kind === "fill" ? pointInPolygon([x, y], P) || distToPath(x, y, P.concat([P[0]])) < 6 : distToPath(x, y, P) < 7) return { sh };
  }
  return null;
}
// Returns true when the object / stroke view took the event.
function objectsPointerDown(e, x, y, t) {
  const f = S.ui.frame;
  if (S.ui.view === "strokes") {
    if (t !== "selection") return false;
    const hit = hitStroke(x, y, genStrokes(f));
    if (!hit) { if (S.ui.genSel) { S.ui.genSel = null; renderAll(); } return false; }
    S.ui.genSel = hit.id; S.ui.sel.clear();
    drag = { kind: "objgen", id: hit.id, x0: x, y0: y, base: { ...(S.doc.stroke_offsets[hit.id] || {}) }, moved: false };
    renderAll(); return true;
  }
  if (t === "brush") { drag = { kind: "objline", pts: [toProp(x, y)] }; return true; }
  if (t === "ellipse") { const p = toProp(x, y); drag = { kind: "objellipse", p0: p, p1: p }; return true; }
  if (t === "polygon") {
    const p = toProp(x, y), D = S.ui.polyDraft || [];
    if (D.length >= 3) { const [sx, sy] = toScreen(D[0]); if (Math.hypot(sx - x, sy - y) < 9) { closePolygon(); return true; } }
    S.ui.polyDraft = D.concat([p]); render(); renderProps(); return true;
  }
  if (t === "selection") {
    const hit = shapeHit(x, y);
    if (!hit) { S.ui.shapeSel = null; renderAll(); return true; }
    S.ui.shapeSel = hit.sh.id;
    drag = hit.i !== undefined ? { kind: "objpt", sh: hit.sh, i: hit.i, moved: false }
                               : { kind: "objmove", sh: hit.sh, last: toProp(x, y), moved: false };
    renderAll(); return true;
  }
  return false;
}
function objectsPointerMove(x, y) {
  const f = S.ui.frame, p = toProp(x, y);
  if (drag.kind === "objline") { const l = toScreen(drag.pts[drag.pts.length - 1]); if (Math.hypot(x - l[0], y - l[1]) > 2) drag.pts.push(p); render(); return; }
  if (drag.kind === "objellipse") { drag.p1 = p; render(); return; }
  if (drag.kind === "objgen") {
    const dx = (x - drag.x0) / paperW(), dy = (y - drag.y0) / paperH();
    if (!drag.moved) { if (Math.hypot(x - drag.x0, y - drag.y0) < 2) return; pushUndo(); drag.moved = true; }
    S.doc.stroke_offsets[drag.id] = { ...drag.base, dx: (drag.base.dx || 0) + dx, dy: (drag.base.dy || 0) + dy };
    // live: shift this stroke on the current frame until the frames are placed again
    const s = genStrokes(f).find((g) => g.id === drag.id);
    if (s) { s.xt += dx - (drag.lastDx || 0); s.yt += dy - (drag.lastDy || 0); drag.lastDx = dx; drag.lastDy = dy; }
    render(); return;
  }
  if (!drag.moved) { pushUndo(); drag.moved = true; }
  const pts = shapeAt(drag.sh, f).map((q) => q.slice());
  if (drag.kind === "objpt") pts[drag.i] = p;
  else { const d = [p[0] - drag.last[0], p[1] - drag.last[1]]; drag.last = p; for (const q of pts) { q[0] += d[0]; q[1] += d[1]; } }
  setShapeKey(drag.sh, f, pts); render();
}
function objectsPointerUp(d) {
  if (d.kind === "objline") { if (d.pts.length >= 3) newShape("line", thin(d.pts)); return; }
  if (d.kind === "objellipse") {
    const [ax, ay] = toScreen(d.p0), [bx, by] = toScreen(d.p1);
    if (Math.abs(ax - bx) > 6 && Math.abs(ay - by) > 6) newShape("fill", ellipsePts(d.p0, d.p1));
    return;
  }
  if (d.kind === "objgen") { if (d.moved) { invalidateShapes(); changed(); renderAll(); } return; }
  if (d.moved) { changed(); renderAll(); }
}
function closePolygon() {
  const D = S.ui.polyDraft; S.ui.polyDraft = null;
  if (D && D.length >= 3) newShape("fill", D); else renderAll();
}
function nudgeGen(change) {
  const id = S.ui.genSel; if (!id) return false;
  pushUndo();
  const o = { dx: 0, dy: 0, da: 0, scale: 1, ...(S.doc.stroke_offsets[id] || {}) };
  change(o); S.doc.stroke_offsets[id] = o;
  invalidateShapes(); changed(); renderAll(); return true;
}
function objectsKey(e) { // keys for the two views; true when handled
  if (S.ui.view === "objects") {
    if (S.ui.polyDraft && e.key === "Enter") { e.preventDefault(); closePolygon(); return true; }
    if (S.ui.polyDraft && e.key === "Escape") { S.ui.polyDraft = null; renderAll(); return true; }
    if ((e.key === "Delete" || e.key === "Backspace") && S.ui.shapeSel) { e.preventDefault(); deleteShape(S.ui.shapeSel); return true; }
  } else if (S.ui.genSel && !e.ctrlKey && !e.metaKey) {
    const step = Math.PI / 36;
    if (e.key === "]") return nudgeGen((o) => { o.da += step; });
    if (e.key === "[") return nudgeGen((o) => { o.da -= step; });
    if (e.key === "=" || e.key === "+") return nudgeGen((o) => { o.scale *= 1.06; });
    if (e.key === "-") return nudgeGen((o) => { o.scale /= 1.06; });
  }
  return false;
}
function deleteShape(id) {
  pushUndo();
  S.doc.shapes = shapes().filter((s) => s.id !== id);
  for (const s of S.doc.shape_strokes[id] || []) delete S.doc.stroke_offsets[s.id];
  delete S.doc.shape_strokes[id];
  S.ui.shapeSel = null; invalidateShapes(); changed(); renderAll();
}
function setView(v) {
  S.ui.view = v; S.ui.polyDraft = null;
  if (v === "strokes" && ["ellipse", "polygon"].includes(S.ui.tool)) setTool("selection");
  renderAll();
}

// ------------------------------------------------------------ properties ---
function objectProps() {
  if (S.ui.view === "strokes") {
    const g = genStrokes(S.ui.frame).find((s) => s.id === S.ui.genSel);
    if (!g) {
      if (!shapes().length) return "";
      const n = Object.values(S.doc.shape_strokes).reduce((t, v) => t + v.length, 0);
      return `<div class="psec"><h4>Strokes view</h4><div class="pinfo">${n ? `The ${n} brush strokes made from your shapes, placed on every frame.
        Click one to adjust it; your change applies on every frame. To animate, go back to <b>Objects</b>.` :
        "No shape has been converted yet: in <b>Objects</b>, select a shape and Convert to strokes."}
        ${S.ui.shapeBusy ? "<br>Placing strokes…" : ""}</div></div>`;
    }
    const o = S.doc.stroke_offsets[g.id];
    return `<div class="psec"><h4>Stroke ${g.id}</h4><div class="pinfo">Made from shape <b>${g.id.split(".")[0]}</b>; it follows the shape on every frame.
      Drag it to move it, [ ] to turn, - = to scale: the change applies on every frame.</div>
      ${o ? `<button class="pbtn" data-obj="resetgen">Undo my changes to this stroke</button>` : ""}</div>`;
  }
  if (S.ui.polyDraft) return `<div class="psec"><h4>Polygon</h4><div class="pinfo">Click to add points; click the first point or press Enter to close; Esc cancels.</div></div>`;
  const sh = shapeById(S.ui.shapeSel), all = shapes();
  if (!sh) {
    const n = all.filter((s) => (S.doc.shape_strokes[s.id] || []).length).length;
    return `<div class="psec"><h4>Objects</h4><div class="pinfo">Draw a fill with Ellipse (E) or Polygon (G), or a line with the Brush (B).
      Select (V) to move a shape or drag its points. Editing a shape on another frame makes a key there; frames between keys are tweened.
      ${all.length ? `<br><b>${all.length}</b> shape${all.length > 1 ? "s" : ""}, ${n} converted to strokes.` : ""}</div>
      ${all.length ? `<button class="pbtn" data-obj="convertall">Convert all to strokes</button>` : ""}</div>`;
  }
  const made = (S.doc.shape_strokes[sh.id] || []).length, ks = shapeKeys(sh);
  const stale = made && sh.converted_from && sh.converted_from !== JSON.stringify(sh.keys[ks[0]]);
  const hex = "#" + sh.color.map((v) => Math.round(v * 255).toString(16).padStart(2, "0")).join("");
  const opt = (v, cur, label) => `<option value="${v}" ${v === cur ? "selected" : ""}>${label}</option>`;
  return `<div class="psec"><h4>${sh.kind === "fill" ? "Fill" : "Line"} ${sh.id}</h4>
    <div class="pinfo">Keys on frame${ks.length > 1 ? "s" : ""} ${ks.map((k) => k + 1).join(", ")}${ks.length < 2 ? " (edit it on another frame to animate it)" : ""}.</div>
    <div class="prow"><label>Color</label><input type="color" data-obj="color" value="${hex}"></div>
    ${sh.kind === "fill" ? `<div class="prow"><label>Strokes</label><select data-obj="style">${opt("hatch", sh.style, "Hatching")}${opt("contour", sh.style, "Contour rings")}${opt("dabs", sh.style, "Dabs")}</select></div>
    <div class="prow"><label>When it shrinks</label><select data-obj="shrink">${opt("auto", sh.shrink, "Automatic")}${opt("shrink", sh.shrink, "Strokes shrink")}${opt("drop", sh.shrink, "Strokes drop out")}</select></div>
    <div class="pinfo">Automatic: hatching and rings shrink (a missing stroke would leave a stripe); dabs drop out.</div>` : `<div class="pinfo">The line becomes robot strokes split where one stroke can't follow it; each stays on its stretch of the line.</div>`}
    <button class="pbtn" data-obj="convert">${made ? "Convert again" : "Convert to strokes"}</button>
    ${made ? `<div class="pinfo">${made} strokes${stale ? ' <span class="warn">(first key changed since: convert again)</span>' : ""}.</div>` : ""}
    <button class="pbtn" data-obj="delete">Delete shape</button></div>`;
}
function bindObjects(body) {
  const q = (s) => body.querySelector(`[data-obj="${s}"]`), sh = shapeById(S.ui.shapeSel);
  const on = (s, ev, fn) => { const el = q(s); if (el) el.addEventListener(ev, fn); };
  on("convertall", "click", async () => { for (const s of shapes()) await convertShape(s); });
  on("convert", "click", () => sh && convertShape(sh));
  on("delete", "click", () => sh && deleteShape(sh.id));
  on("resetgen", "click", () => { pushUndo(); delete S.doc.stroke_offsets[S.ui.genSel]; invalidateShapes(); changed(); renderAll(); });
  on("color", "input", (e) => { const h = e.target.value; sh.color = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); invalidateShapes(); changed(); });
  on("style", "change", (e) => { pushUndo(); sh.style = e.target.value; changed(); renderAll(); toast("Convert again to use the new stroke style."); });
  on("shrink", "change", (e) => { pushUndo(); sh.shrink = e.target.value; invalidateShapes(); changed(); renderAll(); });
}
function syncViewButtons() {
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === S.ui.view));
  document.querySelectorAll('.tool[data-tool="ellipse"], .tool[data-tool="polygon"]').forEach((b) => { b.hidden = S.ui.view !== "objects"; });
}
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
