"""Budget-aware, resumable LLM client with per-call trace and cost logging.

Every call: (1) returns the saved trace if it exists (never re-billed), (2) refuses to start if its worst-case cost
would cross the global abort level or its stage-group cap (in-flight calls are reserved), (3) writes a trace JSON and
an append-only cost-log line. The API key is only ever held inside HttpxTransport and is never logged or returned.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from v02.prompts import prompt_hashes


@dataclass(frozen=True)
class ModelSpec:
    id: str
    slug: str
    price_in: float
    price_out: float
    extra: dict = field(default_factory=dict)


MODELS: dict[str, ModelSpec] = {
    "openai/gpt-4o-mini": ModelSpec("openai/gpt-4o-mini", "gpt4omini", 0.15, 0.60,
                                   {"provider": {"order": ["OpenAI"], "allow_fallbacks": False}}),
    "qwen/qwen3.6-35b-a3b": ModelSpec("qwen/qwen3.6-35b-a3b", "qwen36", 0.10, 0.90,
                                      {"reasoning": {"enabled": False},
                                       "provider": {"order": ["Parasail"], "allow_fallbacks": False}}),
}


class TransportError(Exception):
    """Transport failure. Message carries provider name and HTTP status only, never the key."""

    def __init__(self, msg: str, status: int | None = None, retryable: bool = False) -> None:
        super().__init__(msg)
        self.status = status
        self.retryable = retryable


class BudgetExceeded(Exception):
    """Raised before a call that could push spend past a cap."""


class Transport(Protocol):
    async def post(self, payload: dict) -> dict: ...


def load_key(env_file: Path | None = None) -> str:
    """Read OPENROUTER_API_KEY from the environment, else from a dotenv-style file (comments and spaces tolerated)."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key.strip()
    if env_file and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_API_KEY" and value.strip():
                return value.strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY not found in environment or env file")


class HttpxTransport:
    """Real OpenRouter transport. Only constructed in live mode."""

    URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key: str, timeout: float = 60.0) -> None:
        self._key = api_key
        self._timeout = timeout

    def __repr__(self) -> str:
        return "HttpxTransport(provider=openrouter, key=<hidden>)"

    async def post(self, payload: dict) -> dict:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as c:
                r = await c.post(self.URL, json=payload, headers={"Authorization": f"Bearer {self._key}"})
        except httpx.HTTPError as exc:
            raise TransportError(f"openrouter network error: {type(exc).__name__}", retryable=True) from None
        if r.status_code != 200:
            raise TransportError(f"openrouter HTTP {r.status_code}", status=r.status_code,
                                 retryable=r.status_code in (408, 429) or r.status_code >= 500)
        return r.json()


class Ledger:
    """Append-only cost log; cumulative totals are rebuilt from the file so reruns never forget past spend."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.total = 0.0
        self.by_group: dict[str, float] = defaultdict(float)
        self.rows: list[dict] = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._add(json.loads(line))

    def _add(self, rec: dict) -> None:
        self.rows.append(rec)
        self.total += rec["cost_counted"]
        self.by_group[rec["group"]] += rec["cost_counted"]

    def append(self, rec: dict) -> None:
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        self._add(rec)

    def max_rel_diff(self) -> float:
        """Largest relative gap between computed and provider-reported cost over rows that report one."""
        d = [abs(r["cost_computed"] - r["cost_reported"]) / r["cost_reported"]
             for r in self.rows if r.get("cost_reported")]
        return max(d) if d else 0.0


class LLM:
    def __init__(self, transport: Transport, root: Path, abort_usd: float = 0.95,
                 group_caps: dict[str, float] | None = None, concurrency: int = 8,
                 max_retries: int = 2, backoff: float = 1.0) -> None:
        self.transport = transport
        self.root = root
        self.abort = abort_usd
        self.caps = group_caps or {}
        self.ledger = Ledger(root / "results" / "cost_log.jsonl")
        self.sem = asyncio.Semaphore(concurrency)
        self.lock = asyncio.Lock()
        self.reserved = 0.0
        self.reserved_g: dict[str, float] = defaultdict(float)
        self.max_retries = max_retries
        self.backoff = backoff
        self.hashes = prompt_hashes()

    def trace_path(self, stage: str, model: str, item_id: str, k: int, retry: int) -> Path:
        suffix = f"__r{retry}" if retry else ""
        return self.root / "results" / "traces" / stage / MODELS[model].slug / f"{item_id}__k{k}{suffix}.json"

    def spent(self, group: str | None = None) -> float:
        return self.ledger.total if group is None else self.ledger.by_group[group]

    def _worst(self, spec: ModelSpec, text: str, max_tokens: int) -> float:
        return (len(text) / 3 * spec.price_in + max_tokens * spec.price_out) / 1e6

    async def call(self, *, group: str, stage: str, model: str, item_id: str, k: int, system: str, user: str,
                   template: str, max_tokens: int, temperature: float, logprobs: bool = False,
                   retry: int = 0) -> dict[str, Any]:
        """Run (or replay) one call and return its trace dict."""
        spec = MODELS[model]
        path = self.trace_path(stage, model, item_id, k, retry)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        worst = self._worst(spec, system + user, max_tokens)
        async with self.lock:
            if self.ledger.total + self.reserved + worst > self.abort:
                raise BudgetExceeded(f"global abort ${self.abort:.2f} would be crossed")
            cap = self.caps.get(group)
            if cap is not None and self.ledger.by_group[group] + self.reserved_g[group] + worst > cap:
                raise BudgetExceeded(f"group '{group}' cap ${cap:.2f} would be crossed")
            self.reserved += worst
            self.reserved_g[group] += worst
        try:
            payload: dict[str, Any] = {
                "model": spec.id, "max_tokens": max_tokens, "temperature": temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "usage": {"include": True}, **spec.extra,
            }
            if logprobs:
                payload.update({"logprobs": True, "top_logprobs": 5})
            resp = await self._post(payload)
        finally:
            async with self.lock:
                self.reserved -= worst
                self.reserved_g[group] -= worst
        trace = self._trace(spec, resp, group, stage, item_id, k, system, user, template, payload, worst, retry)
        self.ledger.append({
            "ts": trace["ts"], "group": group, "stage": stage, "model": model, "item_id": item_id, "k": k,
            "retry": retry, "prompt_tokens": trace["usage"]["prompt_tokens"],
            "completion_tokens": trace["usage"]["completion_tokens"],
            "reasoning_tokens": trace["usage"]["reasoning_tokens"],
            "cost_computed": trace["cost_computed"], "cost_reported": trace["cost_reported"],
            "cost_counted": trace["cost_counted"], "provider": trace["provider"],
        })
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return trace

    async def _post(self, payload: dict) -> dict:
        async with self.sem:
            for attempt in range(self.max_retries + 1):
                try:
                    return await self.transport.post(payload)
                except TransportError as exc:
                    if not exc.retryable or attempt == self.max_retries:
                        raise
                    await asyncio.sleep(self.backoff * (2 ** attempt))
        raise AssertionError("unreachable")

    def _trace(self, spec: ModelSpec, resp: dict, group: str, stage: str, item_id: str, k: int, system: str,
               user: str, template: str, payload: dict, worst: float, retry: int) -> dict[str, Any]:
        choice = (resp.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        u = resp.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        rt = int((u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        computed = (pt * spec.price_in + ct * spec.price_out) / 1e6
        reported = u.get("cost")
        counted = max(computed, float(reported)) if (u and (pt or ct)) else worst
        content = ((choice.get("logprobs") or {}).get("content") or [{}])[0]
        return {
            "stage": stage, "group": group, "model": spec.id, "item_id": item_id, "k": k, "retry": retry,
            "template": template, "prompt_hash": self.hashes.get(template),
            "temperature": payload["temperature"], "max_tokens": payload["max_tokens"],
            "system": system, "user": user, "text": text,
            "top_logprobs": content.get("top_logprobs"),
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt},
            "cost_computed": computed, "cost_reported": float(reported) if reported is not None else None,
            "cost_counted": counted, "provider": resp.get("provider"), "resp_model": resp.get("model"),
            "ts": time.time(),
        }
