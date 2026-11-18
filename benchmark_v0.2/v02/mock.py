"""Offline mock transport for tests. Never sees labels; behaviour depends only on prompt text and a hash seed."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re

from v02.client import MODELS, TransportError


class MockTransport:
    def __init__(self, *, fail_first: int = 0, fail_status: int = 503, malformed_rate: float = 0.0,
                 logprobs: bool = True, reasoning_tokens: int = 0, bad_sentence_rate: float = 0.0,
                 p_supported: float = 0.8, key_in_errors: str | None = None) -> None:
        self.calls = 0
        self.payloads: list[dict] = []
        self.fail_first = fail_first
        self.fail_status = fail_status
        self.malformed_rate = malformed_rate
        self.logprobs = logprobs
        self.reasoning_tokens = reasoning_tokens
        self.bad_sentence_rate = bad_sentence_rate
        self.p_supported = p_supported
        self.key_in_errors = key_in_errors

    def _rng(self, user: str) -> random.Random:
        h = hashlib.sha256(f"{user}|{self.calls}".encode("utf-8")).hexdigest()
        return random.Random(int(h[:12], 16))

    async def post(self, payload: dict) -> dict:
        self.calls += 1
        self.payloads.append(payload)
        if self.calls <= self.fail_first:
            msg = f"openrouter HTTP {self.fail_status}"
            raise TransportError(msg, status=self.fail_status, retryable=self.fail_status >= 500 or self.fail_status == 429)
        user = payload["messages"][-1]["content"]
        rng = self._rng(user)
        wants_lp = bool(payload.get("logprobs"))
        text = self._reply(user, rng, wants_lp)
        if not wants_lp and rng.random() < self.malformed_rate:
            text = "Sure! The answer is probably fine."
        spec = MODELS[payload["model"]]
        pt = max(1, len(payload["messages"][0]["content"] + user) // 4)
        ct = max(1, len(text) // 4) + self.reasoning_tokens
        cost = (pt * spec.price_in + ct * spec.price_out) / 1e6
        choice: dict = {"message": {"content": text}}
        if wants_lp and self.logprobs:
            tok = "True" if text.strip() == "True" else "False"
            other = "False" if tok == "True" else "True"
            choice["logprobs"] = {"content": [{"token": tok, "logprob": math.log(0.9), "top_logprobs": [
                {"token": tok, "logprob": math.log(0.9)}, {"token": other, "logprob": math.log(0.08)}]}]}
        return {"choices": [choice], "model": payload["model"], "provider": "MockProvider",
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "cost": cost,
                          "completion_tokens_details": {"reasoning_tokens": self.reasoning_tokens}}}

    def _reply(self, user: str, rng: random.Random, wants_lp: bool) -> str:
        if "numbered list of sentences" in user:
            claims = []
            lines = [ln for ln in user.split("Sentences:\n", 1)[1].splitlines() if ln.strip()]
            for ln in lines:
                m = re.match(r"(\d+)\.\s+(.*)", ln)
                if not m:
                    continue
                idx, sent = int(m.group(1)), m.group(2)
                words = sent.split()
                half = max(1, len(words) // 2)
                for part in (words[:half], words[half:]):
                    if part:
                        s = idx + 99 if rng.random() < self.bad_sentence_rate else idx
                        claims.append({"text": " ".join(part), "sentence": s})
            return json.dumps({"claims": claims})
        if wants_lp:
            return "True" if rng.random() < self.p_supported else "False"
        if rng.random() < self.p_supported:
            return json.dumps({"verdict": "supported", "confidence": round(rng.uniform(0.7, 0.98), 2)})
        verdict = rng.choice(["contradicted", "uncertain"])
        return json.dumps({"verdict": verdict, "confidence": round(rng.uniform(0.05, 0.5), 2)})
