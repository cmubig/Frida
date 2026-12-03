"""Reading an animator's markup as motion units (the Markup tool's interpretation step).

The unit format follows Notational Animating (Shi, Wei, Zhao, Zhao, Kazi, CHI 2026): each
notation decomposes into atomic units of Source (what moves), Path (how), Target (where it
ends), placed on a 30x30 grid over the frame, with secondary notations (text, numbers),
a summary, temporal order, a confidence and any ambiguity. Two differences, both on
purpose:

* the Target is always the animator's next keyframe of the same object (an implicit input),
  never something the model invents, and
* the Path's motion is chosen from a small fixed vocabulary that maps onto stroke
  in-betweening (travel along a mark, spin whole turns, a timing chart), so whatever the
  model says, every frame stays a list of the artist's own strokes.

The editor builds the same units itself from the marks and a word list (no model needed);
`interpret()` asks a vision-language model instead, when the machine running the editor
has ANTHROPIC_API_KEY (Claude) or OPENAI_API_KEY set. The request is the frame with the marks numbered and a 30x30 grid
drawn on it, plus the written note, as in the paper.
"""

from __future__ import annotations

import json
import os
import urllib.request
from typing import List

GRID = 30
MOTIONS = ("travel", "spin", "timing")
PRESETS = ("even", "halves_b", "halves_a", "halves_ab")
CONFIDENCE = ("low", "medium", "high")

PROMPT = f"""You read an animator's markup on one frame of a painted animation.
The image shows the frame with a {GRID}x{GRID} grid (columns and rows 0-{GRID - 1}, origin top-left).
Red marks are the animator's notations, numbered M1, M2, ... at their start. Their note is below.
The object is animated from this keyframe to the animator's NEXT keyframe, which is fixed:
you never invent where it ends, and you never change how it looks.

Decompose the markup into atomic motion units. Each unit is one of:
- "travel": the object follows a drawn mark (give its id in "mark"),
- "spin": whole extra turns ("turns": integer, + = clockwise on screen) on top of the travel,
- "timing": spacing of the in-betweens, "preset" one of
  "even", "halves_b" (slows into the next key), "halves_a" (starts slow), "halves_ab" (slow in and out).
Motion you cannot express with these (e.g. squash, bounce, follow-through) goes in "ambiguous"
with a short reason; do not force it into a unit.

Answer with JSON only: {{"units": [unit, ...]}}, each unit:
{{"id": "u1", "motion": "travel"|"spin"|"timing", "mark": "M1" or null, "turns": int or null,
  "preset": str or null,
  "source": {{"description": str, "roi_grid_box": [x1, y1, x2, y2]}},
  "path": {{"description": str}},
  "target": {{"description": "as in the next keyframe"}},
  "secondary": {{"text": [str], "numbers": [number]}},
  "summary": str, "temporal_order": int,
  "confidence": "low"|"medium"|"high", "ambiguous": [str]}}
"""


def validate_units(units) -> List[dict]:
    """Keep well-formed units; raise if nothing usable is left."""
    if isinstance(units, dict):
        units = units.get("units", [])
    out = []
    for i, u in enumerate(units if isinstance(units, list) else []):
        if not isinstance(u, dict) or u.get("motion") not in MOTIONS:
            continue
        u = dict(u)
        u.setdefault("id", f"u{i + 1}")
        if u["motion"] == "spin":
            try:
                u["turns"] = int(u.get("turns") or 0)
            except (TypeError, ValueError):
                continue
            if not u["turns"]:
                continue
        if u["motion"] == "timing" and u.get("preset") not in PRESETS:
            continue
        if u["motion"] == "travel" and not isinstance(u.get("mark"), str):
            continue
        box = (u.get("source") or {}).get("roi_grid_box")
        if box is not None:
            try:
                box = [min(max(int(round(float(v))), 0), GRID - 1) for v in box][:4]
                u["source"] = {**u["source"], "roi_grid_box": box if len(box) == 4 else None}
            except (TypeError, ValueError):
                u["source"] = {**u["source"], "roi_grid_box": None}
        if u.get("confidence") not in CONFIDENCE:
            u["confidence"] = "medium"
        u["ambiguous"] = [str(a) for a in (u.get("ambiguous") or [])]
        out.append(u)
    return out


def _parse_json(text: str) -> dict:
    """The model's JSON answer, tolerating code fences or a sentence around it."""
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j < i:
        raise RuntimeError("The language model did not answer with JSON.")
    return json.loads(text[i:j + 1])


def _ask_claude(image_data_url: str, prompt: str, model: str, api_key: str, timeout: float) -> str:
    media, data = image_data_url.split(",", 1)
    media_type = media.split(":", 1)[1].split(";", 1)[0] if ":" in media else "image/png"
    body = {"model": model, "max_tokens": 4000, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}},
        {"type": "text", "text": prompt},
    ]}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": api_key,
                                          "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    return "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")


def _ask_openai(image_data_url: str, prompt: str, model: str, api_key: str, timeout: float) -> str:
    body = {"model": model, "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_data_url}},
    ]}]}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    return resp["choices"][0]["message"]["content"]


def interpret(image_data_url: str, note: str, model: str = None, api_key: str = None,
              timeout: float = 120.0, provider: str = None) -> dict:
    """Ask a vision-language model for motion units: Claude if ANTHROPIC_API_KEY is set
    (model NOTATION_MODEL, default claude-sonnet-5-5), else OpenAI if OPENAI_API_KEY is set
    (default o3, as in Notational Animating)."""
    if provider is None:
        provider = "claude" if (os.environ.get("ANTHROPIC_API_KEY") or (api_key and not os.environ.get("OPENAI_API_KEY"))) \
            else "openai" if os.environ.get("OPENAI_API_KEY") else None
    if provider == "claude":
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        model = model or os.environ.get("NOTATION_MODEL", "claude-sonnet-5-5")
        ask = _ask_claude
    elif provider == "openai":
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        model = model or os.environ.get("NOTATION_MODEL", "o3")
        ask = _ask_openai
    else:
        api_key = None
    if not api_key:
        raise RuntimeError("No language model available: set ANTHROPIC_API_KEY (Claude) or OPENAI_API_KEY "
                           "on the machine running the editor (python -m inbetween.app). The word-list "
                           "reading still works.")
    text = ask(image_data_url, PROMPT + f"\nAnimator's note: {note!r}", model, api_key, timeout)
    units = validate_units(_parse_json(text))
    if not units:
        raise RuntimeError("The language model's answer had no usable motion units.")
    return {"units": units, "model": model}
