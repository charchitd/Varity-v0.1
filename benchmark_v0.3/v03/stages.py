"""v0.3 verification passes: one verifier call per sub-claim, parameterised by pass index k and temperature."""

from __future__ import annotations

import asyncio
from pathlib import Path

from v02 import prompts as P
from v02.client import LLM, MODELS
from v02.stages import read_jsonl, verdict_call, write_jsonl


async def verify_pass(llm: LLM, model: str, root: Path, *, group: str, stage: str, k: int, temperature: float,
                      limit: int | None = None) -> list[dict]:
    """Verify every sub-claim (or the first `limit`) once. Replays existing traces without billing."""
    recs = [r for r in read_jsonl(root / "data" / "subclaims.jsonl") if r["ok"]]
    jobs = [(r, c) for r in recs for c in r["claims"]]
    if limit is not None:
        jobs = jobs[:limit]

    async def one(r: dict, c: dict) -> dict:
        parsed, tr = await verdict_call(llm, group=group, stage=stage, model=model, item_id=c["cid"], k=k,
                                        rendered=P.render_claim(c["text"]), temperature=temperature)
        return {"passage_id": r["passage_id"], "cid": c["cid"], "parse_ok": parsed is not None,
                "verdict": parsed["verdict"] if parsed else None, "provider": tr.get("provider")}

    rows = list(await asyncio.gather(*(one(r, c) for r, c in jobs)))
    suffix = "" if limit is None else f"_first{limit}"
    write_jsonl(root / "results" / "derived" / f"{stage}_{MODELS[model].slug}{suffix}.jsonl", rows)
    return rows


def probe_gate(rows: list[dict], pinned: str = "Parasail") -> dict:
    """Preregistered Llama gate: parse rate >= 95% and every call served by the pinned provider."""
    n = len(rows)
    parse = sum(r["parse_ok"] for r in rows) / n if n else 0.0
    providers = sorted({str(r["provider"]) for r in rows})
    return {"n": n, "parse_rate": parse, "providers": providers,
            "pass": n > 0 and parse >= 0.95 and providers == [pinned]}
