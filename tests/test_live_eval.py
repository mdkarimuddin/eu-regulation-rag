"""Unit tests for the live HTTP target (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from llmeval.targets import TargetError

from eurag import live_eval

ROOT = Path(__file__).resolve().parents[1]


class _FakeResp:
    def __init__(self, payload: dict, status: int = 200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_ask_posts_question_and_maps_output(monkeypatch):
    monkeypatch.setenv("EURAG_LIVE_URL", "https://example.test")
    monkeypatch.setenv("EURAG_LIVE_TIMEOUT", "5")
    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["body"] = json.loads(req.data.decode())
        seen["timeout"] = timeout
        return _FakeResp(
            {
                "answer": "72 hours [gdpr-art-33].",
                "cited": ["gdpr-art-33"],
                "sources": ["gdpr-art-33", "gdpr-art-34"],
                "tokens_in": 10,
                "tokens_out": 5,
            }
        )

    with patch("eurag.live_eval.urllib.request.urlopen", fake_urlopen):
        out = live_eval.ask("Within how many hours?")
    assert seen["url"] == "https://example.test/ask"
    assert seen["body"] == {"question": "Within how many hours?"}
    assert seen["timeout"] == 5.0
    assert out.answer.startswith("72 hours")
    assert out.cited == ["gdpr-art-33"]
    assert out.sources[0] == "gdpr-art-33"


def test_wake_hits_health(monkeypatch):
    monkeypatch.setenv("EURAG_LIVE_URL", "https://example.test/")

    def fake_urlopen(req, timeout=None):
        assert req.full_url == "https://example.test/health"
        return _FakeResp({"status": "ok", "llm_key_set": True, "chunks": 1})

    with patch("eurag.live_eval.urllib.request.urlopen", fake_urlopen):
        assert live_eval.wake()["status"] == "ok"


def test_ask_wraps_network_errors(monkeypatch):
    monkeypatch.setenv("EURAG_LIVE_URL", "https://example.test")

    def boom(*args, **kwargs):
        raise TimeoutError("slow")

    with patch("eurag.live_eval.urllib.request.urlopen", boom):
        with pytest.raises(TargetError, match="live /ask failed"):
            live_eval.ask("a real question here")


def test_live_smoke_yaml_loads():
    data = yaml.safe_load((ROOT / "eval" / "live_smoke.yaml").read_text(encoding="utf-8"))
    assert len(data["cases"]) >= 6
    assert sum(1 for c in data["cases"] if c.get("expect_refusal")) >= 2
