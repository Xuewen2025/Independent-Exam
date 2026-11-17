"""
independent_examiner/stage6_exam_composition/llm_client.py

Minimal OpenAI-compatible chat client (OpenRouter by default; see
configs/composer.yaml), stdlib only so it runs in either environment.

Stage 14 reliability controls implemented here:
  - temperature 0 (+ fixed seed where the provider honours it);
  - JSON-object response format requested;
  - EVERY call (full prompt, full raw response, requested + served model
    id, usage, timestamps) is written to the call log before the response
    is parsed, so even rejected outputs are auditable.

Spending cap (optional, cfg["budget"] = {"usd": x, "ledger": path}): every
call's provider-reported cost (OpenRouter `usage.cost`) is appended to a
JSONL ledger shared by all processes of one experiment; a call is refused
(BudgetExceeded) once the ledger total reaches the cap, and a response
without a reported cost aborts the run (the cap could not be guaranteed).

Transport failures (HTTP 429/5xx, timeouts) are retried with backoff;
content is never retried or repaired here -- invalid JSON / schema
violations are the caller's to reject.
"""

from __future__ import annotations

import datetime
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


class LLMError(RuntimeError):
    pass


class BudgetExceeded(LLMError):
    pass


def ledger_total(path: Path) -> float:
    path = Path(path)
    if not path.exists():
        return 0.0
    with open(path) as f:
        return sum(float(json.loads(line)["cost_usd"]) for line in f if line.strip())


@dataclass
class LLMResponse:
    content: str
    requested_model: str
    served_model: str
    log_path: Path


class LLMClient:
    def __init__(self, cfg: Dict[str, Any], log_dir: Path) -> None:
        self.cfg = cfg
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        key = os.environ.get(cfg["api_key_env"])
        if not key:
            raise LLMError(f"environment variable {cfg['api_key_env']} is not set")
        self._key = key
        self._counter = len(list(self.log_dir.glob("*.json")))

    def chat(self, messages: List[Dict[str, str]], call_name: str) -> LLMResponse:
        body: Dict[str, Any] = {
            "model": self.cfg["model"],
            "messages": messages,
            "temperature": self.cfg.get("temperature", 0.0),
            "max_tokens": self.cfg.get("max_tokens", 8192),
        }
        if self.cfg.get("seed") is not None:
            body["seed"] = self.cfg["seed"]
        if self.cfg.get("request_json_object", True):
            body["response_format"] = {"type": "json_object"}
        budget = self.cfg.get("budget")
        if budget:
            body["usage"] = {"include": True}  # OpenRouter: report the call's cost
            spent = ledger_total(budget["ledger"])
            if spent >= float(budget["usd"]):
                raise BudgetExceeded(f"{call_name}: budget ${budget['usd']} reached (spent ${spent:.4f}); call refused")

        self._counter += 1
        log_path = self.log_dir / f"{self._counter:02d}_{call_name}.json"
        record: Dict[str, Any] = {
            "call_name": call_name,
            "provider": self.cfg.get("provider"),
            "base_url": self.cfg["base_url"],
            "request": body,
            "started_utc": datetime.datetime.utcnow().isoformat() + "Z",
        }
        raw = self._post_with_retries(body, record)
        record["finished_utc"] = datetime.datetime.utcnow().isoformat() + "Z"
        record["response"] = raw
        if budget:
            cost = (raw.get("usage") or {}).get("cost")
            if cost is not None:
                with open(budget["ledger"], "a") as f:
                    f.write(json.dumps({"utc": record["finished_utc"], "call": call_name, "log": str(log_path), "model": raw.get("model"), "cost_usd": float(cost)}) + "\n")
        with open(log_path, "w") as f:
            json.dump(record, f, indent=2)

        if "error" in raw:
            raise LLMError(f"{call_name}: provider error {raw['error']} (log: {log_path})")
        if budget and (raw.get("usage") or {}).get("cost") is None:
            raise BudgetExceeded(f"{call_name}: provider reported no cost; cannot enforce the budget (log: {log_path})")
        try:
            content = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{call_name}: malformed provider response (log: {log_path})") from exc
        if not content:
            raise LLMError(f"{call_name}: empty completion (log: {log_path})")
        return LLMResponse(
            content=content,
            requested_model=self.cfg["model"],
            served_model=raw.get("model", "unknown"),
            log_path=log_path,
        )

    def _post_with_retries(self, body: Dict[str, Any], record: Dict[str, Any], attempts: int = 6) -> Dict[str, Any]:
        data = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"}
        transport_errors: List[str] = []
        for attempt in range(attempts):
            req = urllib.request.Request(self.cfg["base_url"], data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.get("timeout_s", 300)) as resp:
                    out = json.load(resp)
                record["transport_errors"] = transport_errors
                return out
            except urllib.error.HTTPError as exc:
                payload = exc.read().decode(errors="replace")[:2000]
                transport_errors.append(f"HTTP {exc.code}: {payload}")
                if exc.code not in (408, 429, 500, 502, 503, 504):
                    record["transport_errors"] = transport_errors
                    raise LLMError(f"HTTP {exc.code} from {self.cfg['base_url']}: {payload}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                transport_errors.append(f"{type(exc).__name__}: {exc}")
            time.sleep(min(60, 5 * 2**attempt))
        record["transport_errors"] = transport_errors
        raise LLMError(f"giving up after {attempts} attempts: {transport_errors[-1]}")


def parse_json_object(content: str, call_name: str) -> Dict[str, Any]:
    """Strict: the completion must be exactly one JSON object (a single
    surrounding ```json fence is tolerated, nothing else)."""
    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines[-1].strip() != "```":
            raise LLMError(f"{call_name}: unterminated code fence")
        text = "\n".join(lines[1:-1]).strip()
    def _no_duplicate_keys(pairs):
        keys = [k for k, _ in pairs]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise LLMError(f"{call_name}: JSON object repeats keys {dup} (malformed output, rejected)")
        return dict(pairs)

    try:
        obj = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as exc:
        raise LLMError(f"{call_name}: response is not valid JSON ({exc})") from exc
    if not isinstance(obj, dict):
        raise LLMError(f"{call_name}: response JSON is not an object")
    return obj

