"""Markup -> motion units by a language model (inbetween/notation.py), with the model mocked."""

import io
import json

import pytest

from inbetween import notation


def test_validate_units_keeps_only_usable():
    units = notation.validate_units({"units": [
        {"motion": "travel", "mark": "M1", "source": {"roi_grid_box": [-3, 2.4, 40, "7"]}},
        {"motion": "spin", "turns": "2", "confidence": "very"},
        {"motion": "spin", "turns": 0},               # no turn: dropped
        {"motion": "timing", "preset": "bouncy"},     # not in the vocabulary: dropped
        {"motion": "squash"},                          # not a supported motion: dropped
        {"motion": "travel"},                          # travel without a mark: dropped
    ]})
    assert [u["motion"] for u in units] == ["travel", "spin"]
    assert units[0]["source"]["roi_grid_box"] == [0, 2, 29, 7]
    assert units[1]["turns"] == 2 and units[1]["confidence"] == "medium"


def test_interpret_without_key_explains(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        notation.interpret("data:image/png;base64,AAAA", "slow in")


def test_interpret_sends_image_and_note(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["body"] = json.loads(req.data)
        seen["auth"] = req.headers["Authorization"]
        answer = {"units": [{"motion": "timing", "preset": "halves_ab", "confidence": "high"}]}
        return io.StringIO(json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}]}))

    monkeypatch.setattr(notation.urllib.request, "urlopen", fake_urlopen)
    out = notation.interpret("data:image/png;base64,AAAA", "slow in and out", model="o3", api_key="k",
                             provider="openai")
    content = seen["body"]["messages"][0]["content"]
    assert seen["auth"] == "Bearer k" and seen["body"]["model"] == "o3"
    assert "slow in and out" in content[0]["text"] and "30x30" in content[0]["text"]
    assert content[1]["image_url"]["url"].startswith("data:image/png")
    assert out["units"][0]["preset"] == "halves_ab"


def test_interpret_with_claude(monkeypatch):
    """ANTHROPIC_API_KEY picks Claude: image as base64, note in the prompt, JSON read even
    with a code fence around it."""
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data)
        seen["key"] = req.headers["X-api-key"]
        answer = {"units": [{"motion": "spin", "turns": -2, "confidence": "high"}]}
        return io.StringIO(json.dumps({"content": [{"type": "text", "text": "```json\n" + json.dumps(answer) + "\n```"}]}))

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ck")
    monkeypatch.delenv("NOTATION_MODEL", raising=False)
    monkeypatch.setattr(notation.urllib.request, "urlopen", fake_urlopen)
    out = notation.interpret("data:image/png;base64,AAAA", "spin twice counterclockwise")
    content = seen["body"]["messages"][0]["content"]
    assert seen["url"].endswith("/v1/messages") and seen["key"] == "ck"
    assert seen["body"]["model"] == "claude-sonnet-5-5" and out["model"] == "claude-sonnet-5-5"
    assert content[0]["source"] == {"type": "base64", "media_type": "image/png", "data": "AAAA"}
    assert "spin twice counterclockwise" in content[1]["text"]
    assert out["units"][0]["turns"] == -2
