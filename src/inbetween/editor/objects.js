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
// Layers, as in ToonSquid / After Effects: a row each in the timeline (eye = show, lock =
// no edits, double-click = rename, drag = reorder, + New Layer at the bottom). The top row
// is in front: it is drawn and painted last. New shapes go on the selected layer; hidden
// layers are neither shown nor exported. The timeline's first row, "Drawn strokes", holds
// strokes drawn directly in the Strokes view (the keyframe file's own keys).
// Document fields: layers [{id, name, visible, locked}] (front first), shapes [{id, layer,
// kind: "fill" | "line", keys: {frame: [[x, y], ...]}, color, style, shrink, order}],
// shape_strokes {shape id: [stroke at the shape's first key, ...]}, stroke_offsets {stroke
// id: {dx, dy, da, scale}}.

S.ui.view = "objects";
S.ui.shapeSel = null;      // selected shape id (object view)
S.ui.genSel = null;        // selected generated stroke id (stroke view)
S.ui.polyDraft = null;     // polygon being clicked out: [[x, y], ...]
S.ui.shapeFrames = {};     // frame -> strokes placed from the shapes
S.ui.shapeFramesOk = false;
S.ui.shapeBusy = false;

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
function invalidateShapes() { S.ui.shapeFramesOk = false; if (S.ui.shapeBusy) S.ui.shapeDirty = true; } // placed again after a change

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
  const L = activeLayer();
  if (!L.visible || L.locked) { toast(`${L.name} is ${L.locked ? "locked" : "hidden"}: pick another layer or ${L.locked ? "unlock" : "show"} it.`); renderAll(); return; }
  pushUndo();
  const n = (S.doc.editor.next_shape || 1);
  S.doc.editor.next_shape = n + 1;
  const sh = { id: `sh${n}`, layer: L.id, kind, keys: {}, color: kind === "fill" ? [0.9, 0.42, 0.12] : [0.12, 0.2, 0.45],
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
  for (const sh of shapesBackToFront()) {
    if (!layerOf(sh).visible) continue;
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
function drawShapeKeys() { // each layer's row: its shapes' keys (squares) and the span they animate over
  layers().forEach((L, r) => {
    const y = HEAD + ROW * (r + 1) + ROW / 2;
    if (L.id === S.ui.layer) { tctx.fillStyle = "rgba(74,163,255,.10)"; tctx.fillRect(0, y - ROW / 2, tl.width, ROW - 1); }
    for (const sh of shapes().filter((x) => x.layer === L.id)) {
      const ks = shapeKeys(sh), on = sh.id === S.ui.shapeSel, dim = !L.visible;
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
  const ask = (frames) => api("/api/shapes/frames", { shapes: made, shape_strokes: S.doc.shape_strokes,
    offsets: S.doc.stroke_offsets, timing: S.doc.timing, frames });
  const take = (res) => { // paint order: back layers first, then shape order, then the shape's own stroke order
    const out = {};
    for (const [f, v] of Object.entries(res.frames)) {
      for (const st of v) st.order = rank[st.id.split(".")[0]] + (st.order % 1000);
      out[+f] = v.sort((a, b) => a.order - b.order);
    }
    return out;
  };
  S.ui.shapeBusy = true; status("Placing strokes on the shapes…");
  const ver = (S.ui.shapeVer = (S.ui.shapeVer || 0) + 1);
  try {
    S.ui.shapeFrames = take(await ask([cur])); S.ui.shapeFramesOk = true; render();
    const rest = take(await ask(all));
    if (ver === S.ui.shapeVer) S.ui.shapeFrames = rest;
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
    const res = await api("/api/shapes/convert", { shape: sh, order: sh.order + 1 });
    pushUndo();
    S.doc.shape_strokes[sh.id] = res.strokes;
    sh.converted_from = JSON.stringify(sh.keys[shapeKeys(sh)[0]]);
    invalidateShapes(); changed(); renderAll();
    toast(`${sh.id}: ${res.strokes.length} strokes. Switch to the Strokes view to see them.`);
  } catch (e) { toast(`Could not convert: ${e.message}. If you just applied a patch, restart the editor server.`); }
}

// ----------------------------------------------------------------- input ---
function shapeHit(x, y) {
  const f = S.ui.frame, sel = shapeById(S.ui.shapeSel);
  if (sel && editable(sel)) {
    const pts = shapeAt(sel, f);
    for (let i = 0; i < pts.length; i++) { const [sx, sy] = toScreen(pts[i]); if (Math.hypot(sx - x, sy - y) < 7) return { sh: sel, i }; }
  }
  for (const sh of shapesBackToFront().reverse()) {
    if (!editable(sh)) continue;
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
    S.ui.shapeSel = hit.sh.id; S.ui.layer = hit.sh.layer;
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
    return `<div class="psec"><h4>Objects · ${activeLayer().name.replace(/</g, "&lt;")}</h4><div class="pinfo">Draw a fill with Ellipse (E) or Polygon (G), or a line with the Brush (B): it goes on the selected layer (timeline, left; + New Layer at the bottom).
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
    <div class="prow"><label>Layer</label><select data-obj="layer">${layers().map((l) => opt(l.id, sh.layer, l.name)).join("")}</select></div>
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
  on("layer", "change", (e) => { pushUndo(); sh.layer = e.target.value; S.ui.layer = sh.layer; invalidateShapes(); changed(); renderAll(); });
  on("color", "input", (e) => { const h = e.target.value; sh.color = [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); invalidateShapes(); changed(); });
  on("style", "change", (e) => { pushUndo(); sh.style = e.target.value; changed(); renderAll(); toast("Convert again to use the new stroke style."); });
  on("shrink", "change", (e) => { pushUndo(); sh.shrink = e.target.value; invalidateShapes(); changed(); renderAll(); });
}
function syncViewButtons() {
  document.querySelectorAll("[data-view]").forEach((b) => b.classList.toggle("on", b.dataset.view === S.ui.view));
  document.querySelectorAll('.tool[data-tool="ellipse"], .tool[data-tool="polygon"]').forEach((b) => { b.hidden = S.ui.view !== "objects"; });
}
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
