"""HTTP target for the live Render demo.

HttpTarget in llm-eval-harness POSTs ``{"input": ...}`` with a 30s timeout.
This app expects ``{"question": ...}`` and Free-tier cold starts often need longer,
so CI uses this callable instead:

    EURAG_LIVE_URL=https://eu-regulation-rag.onrender.com \\
      llmeval run eval/live_smoke.yaml --target eurag.live_eval:ask \\
      --scorers exact_match citation safety --thresholds eval/thresholds_live.yaml
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from llmeval.targets import Output, TargetError, coerce

DEFAULT_BASE = "https://eu-regulation-rag.onrender.com"


def _base() -> str:
    return os.environ.get("EURAG_LIVE_URL", DEFAULT_BASE).rstrip("/")


def _timeout() -> float:
    return float(os.environ.get("EURAG_LIVE_TIMEOUT", "120"))


def wake() -> dict:
    """Hit /health so a spun-down Free service starts before the first /ask."""
    url = f"{_base()}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=_timeout()) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise TargetError(f"wake {_base()}/health failed: {exc}") from exc


def ask(question: str) -> Output:
    """POST /ask with ``question`` and map the JSON body to an Output."""
    url = f"{_base()}/ask"
    body = json.dumps({"question": question}).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=_timeout()) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise TargetError(f"live /ask failed: {exc}") from exc
    return coerce(payload)
