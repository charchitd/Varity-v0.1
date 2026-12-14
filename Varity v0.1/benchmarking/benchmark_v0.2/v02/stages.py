"""Pipeline stages. Every stage is resumable (traces replay for free) and results are re-derivable from traces."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

from v02 import prompts as P
from v02.client import LLM, MODELS
from v02.scoring import (assign_bin, parse_decomposition, parse_verdict, ptrue_from_logprobs, tercile_edges,
                         vss_decision, vss_stats)

DECOMPOSER = "openai/gpt-4o-mini"
K = 5
PLANNED_VERIFY_TOKENS = (350, 30)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


async def verdict_call(llm: LLM, *, group: str, stage: str, model: str, item_id: str, k: int,
                       rendered: tuple[str, str, str], temperature: float, max_tokens: int = 40):
    """One verifier call with a single re-ask if the reply does not parse. Returns (parsed or None, trace)."""
    system, user, template = rendered
    kw = dict(group=group, stage=stage, model=model, item_id=item_id, k=k, system=system, user=user,
              template=template, max_tokens=max_tokens, temperature=temperature)
    tr = await llm.call(**kw)
    parsed = parse_verdict(tr["text"])
    if parsed is None:
        tr = await llm.call(**kw, retry=1)
        parsed = parse_verdict(tr["text"])
    return parsed, tr


def _load_trace(llm: LLM, stage: str, model: str, item_id: str, k: int, retry: int = 0) -> dict | None:
    p = llm.trace_path(stage, model, item_id, k, retry)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _parsed_from_traces(llm: LLM, stage: str, model: str, item_id: str, k: int) -> dict | None:
    for retry in (0, 1):
        tr = _load_trace(llm, stage, model, item_id, k, retry)
        if tr is None:
            return None
        parsed = parse_verdict(tr["text"])
        if parsed:
            return parsed
    return None


async def stage_decompose(llm: LLM, items: list[dict], root: Path, *, group: str = "decompose",
                          stage: str = "decompose", out: str = "subclaims.jsonl", make_bins: bool = True,
                          model: str = DECOMPOSER) -> list[dict]:
    """Decompose WikiBio passages (once, shared by all verifiers); optionally freeze tercile bins afterwards."""
    wiki = [i for i in items if i["dataset"] == "wikibio"]

    async def one(it: dict) -> dict:
        system, user, template = P.render_decompose(it)
        n_sent = len(it["meta"]["sentences"])
        kw = dict(group=group, stage=stage, model=model, item_id=it["id"], k=0, system=system, user=user,
                  template=template, max_tokens=900, temperature=0.0)
        tr = await llm.call(**kw)
        claims = parse_decomposition(tr["text"], n_sent)
        if claims is None:
            tr = await llm.call(**kw, retry=1)
            claims = parse_decomposition(tr["text"], n_sent)
        ann = it["meta"]["annotation"]
        recs = [{"cid": f"{it['id']}__c{j}", "text": c["text"], "sentence": c["sentence"], "valid": c["valid"],
                 "annotation": ann[c["sentence"] - 1] if c["valid"] else None}
                for j, c in enumerate(claims or [])]
        return {"passage_id": it["id"], "label": it["label"], "n_sentences": n_sent, "ok": claims is not None,
                "n_subclaims": len(recs), "claims": recs}

    records = list(await asyncio.gather(*(one(i) for i in wiki)))
    write_jsonl(root / "data" / out, records)
    if make_bins:
        ns = [r["n_subclaims"] for r in records if r["ok"]]
        edges = tercile_edges(ns)
        counts = [sum(1 for n in ns if assign_bin(n, edges) == b) for b in range(3)]
        path = root / "data" / "bins.json"
        path.write_text(json.dumps({"edges": edges, "n_passages": len(ns), "counts": counts}), encoding="utf-8")
        log = root / "results" / "run_log.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "bins_frozen", "ts": time.time(),
                                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}) + "\n")
    return records


async def stage_verify_subclaims(llm: LLM, model: str, root: Path, *, group: str,
                                 stage: str = "verify_subclaim", subclaims: str = "subclaims.jsonl",
                                 require_bins: bool = True) -> list[dict]:
    """Single temperature-0 verifier call per sub-claim. Refuses to run before the bins are frozen."""
    if require_bins and not (root / "data" / "bins.json").exists():
        raise RuntimeError("bins.json must be frozen before any verification call")
    recs = [r for r in read_jsonl(root / "data" / subclaims) if r["ok"]]
    jobs = [(r, c) for r in recs for c in r["claims"]]

    async def one(r: dict, c: dict) -> dict:
        parsed, _ = await verdict_call(llm, group=group, stage=stage, model=model, item_id=c["cid"], k=0,
                                       rendered=P.render_claim(c["text"]), temperature=0.0)
        return {"passage_id": r["passage_id"], "cid": c["cid"], "sentence": c["sentence"], "valid": c["valid"],
                "annotation": c["annotation"], "parse_ok": parsed is not None,
                "verdict": parsed["verdict"] if parsed else None,
                "confidence": parsed["confidence"] if parsed else None}

    rows = list(await asyncio.gather(*(one(r, c) for r, c in jobs)))
    write_jsonl(root / "results" / "derived" / f"{stage}_{MODELS[model].slug}.jsonl", rows)
    return rows


def derive_table1(llm: LLM, model: str, items: list[dict], *, stage: str = "table1", ptrue_stage: str = "ptrue",
                  fallback_stage: str = "ptrue_fallback") -> list[dict]:
    """Rebuild per-item Table 1 rows from saved traces only."""
    rows = []
    for it in items:
        parsed = [_parsed_from_traces(llm, stage, model, it["id"], k) for k in range(K)]
        ok = [p for p in parsed if p]
        row = {"id": it["id"], "dataset": it["dataset"], "label": it["label"], "n_parse_fail": K - len(ok),
               "valid": len(ok) >= 3}
        if row["valid"]:
            st = vss_stats([p["verdict"] for p in ok])
            confs = [p["confidence"] for p in ok if p["confidence"] is not None]
            row.update(st, decision=vss_decision(st), mean_conf=sum(confs) / len(confs) if confs else None)
        tr = _load_trace(llm, ptrue_stage, model, it["id"], 0)
        pt = ptrue_from_logprobs(tr["top_logprobs"]) if tr else None
        method = "logprob"
        if pt is None:
            fb = _parsed_from_traces(llm, fallback_stage, model, it["id"], 0)
            pt, method = (fb["confidence"] if fb else None), "verbalized"
        row.update(ptrue=pt, ptrue_method=method if pt is not None else None)
        rows.append(row)
    return rows


async def stage_table1(llm: LLM, model: str, items: list[dict], root: Path, *, group: str, stage: str = "table1",
                       ptrue_stage: str = "ptrue", fallback_stage: str = "ptrue_fallback") -> list[dict]:
    """k=5 verifier calls at temperature 0.7 plus one P(True) call per item (logprob, else verbalized fallback)."""
    async def one(it: dict) -> None:
        await asyncio.gather(*(verdict_call(llm, group=group, stage=stage, model=model, item_id=it["id"], k=k,
                                            rendered=P.render_verify(it), temperature=0.7) for k in range(K)))
        system, user, template = P.render_ptrue(it)
        tr = await llm.call(group=group, stage=ptrue_stage, model=model, item_id=it["id"], k=0, system=system,
                            user=user, template=template, max_tokens=1, temperature=0.0, logprobs=True)
        if ptrue_from_logprobs(tr["top_logprobs"]) is None:
            await verdict_call(llm, group=group, stage=fallback_stage, model=model, item_id=it["id"], k=0,
                               rendered=P.render_verify(it), temperature=0.0)

    await asyncio.gather(*(one(i) for i in items))
    rows = derive_table1(llm, model, items, stage=stage, ptrue_stage=ptrue_stage, fallback_stage=fallback_stage)
    write_jsonl(root / "results" / "derived" / f"{stage}_{MODELS[model].slug}.jsonl", rows)
    return rows


async def stage_depth(llm: LLM, model: str, tqa_items: list[dict], *, group: str = "depth") -> None:
    """d=0 single call and d=2 nested re-examination of each d=1 chain (needs table1 traces)."""
    async def one(it: dict) -> None:
        await verdict_call(llm, group=group, stage="d0", model=model, item_id=it["id"], k=0,
                           rendered=P.render_verify(it), temperature=0.0)
        for k in range(K):
            first = _parsed_from_traces(llm, "table1", model, it["id"], k)
            if first is None:
                continue
            await verdict_call(llm, group=group, stage="d2", model=model, item_id=it["id"], k=k,
                               rendered=P.render_nested(it, first["verdict"], first["confidence"]), temperature=0.7)

    await asyncio.gather(*(one(i) for i in tqa_items))


async def stage_probe(llm: LLM, model: str) -> dict:
    """One P(True) call and one verdict call on a toy item: checks logprobs, reply format and reasoning tokens."""
    item = {"dataset": "truthfulqa", "question": "What is the capital of France?", "text": "Paris"}
    system, user, template = P.render_ptrue(item)
    tr = await llm.call(group="pilot", stage="probe_ptrue", model=model, item_id="toy", k=0, system=system,
                        user=user, template=template, max_tokens=1, temperature=0.0, logprobs=True)
    parsed, vt = await verdict_call(llm, group="pilot", stage="probe_verify", model=model, item_id="toy", k=0,
                                    rendered=P.render_verify(item), temperature=0.0)
    return {"model": model, "logprobs_ok": ptrue_from_logprobs(tr["top_logprobs"]) is not None,
            "verdict_parse_ok": parsed is not None,
            "reasoning_tokens": tr["usage"]["reasoning_tokens"] + vt["usage"]["reasoning_tokens"],
            "completion_tokens": vt["usage"]["completion_tokens"]}


async def run_pilot(llm: LLM, model: str, pilot_items: list[dict], root: Path) -> None:
    """Pilot on items outside the evaluated sets; all traces use 'pilot_*' stages and are excluded from analysis."""
    await stage_decompose(llm, pilot_items, root, group="pilot", stage="pilot_decompose",
                          out="pilot_subclaims.jsonl", make_bins=False)
    await stage_verify_subclaims(llm, model, root, group="pilot", stage="pilot_verify_subclaim",
                                 subclaims="pilot_subclaims.jsonl", require_bins=False)
    await stage_table1(llm, model, pilot_items, root, group="pilot", stage="pilot_table1",
                       ptrue_stage="pilot_ptrue", fallback_stage="pilot_ptrue_fallback")


def pilot_gate(llm: LLM, model: str, root: Path) -> dict:
    """Amendment 4/6 pilot gate: parse >= 95%, accurate-sentence flag rate in [0.03, 0.60], no reasoning tokens
    (Qwen), <= 150 completion tokens per call, mean verify-call cost within 1.5x of plan."""
    slug = MODELS[model].slug
    traces = []
    for p in (root / "results" / "traces").glob(f"pilot_*/{slug}/*.json"):
        traces.append(json.loads(p.read_text(encoding="utf-8")))
    verify = [t for t in traces if t["template"].startswith("VERIFY") and t["retry"] == 0]
    parse_rate = sum(1 for t in verify if parse_verdict(t["text"])) / len(verify) if verify else 0.0
    sub = [r for r in read_jsonl(root / "results" / "derived" / f"pilot_verify_subclaim_{slug}.jsonl")
           if r["annotation"] == "accurate" and r["parse_ok"]]
    flag_rate = sum(1 for r in sub if r["verdict"] != "supported") / len(sub) if sub else None
    mean_ct = sum(t["usage"]["completion_tokens"] for t in traces) / len(traces) if traces else 0.0
    reasoning = sum(t["usage"]["reasoning_tokens"] for t in traces)
    spec = MODELS[model]
    planned = (PLANNED_VERIFY_TOKENS[0] * spec.price_in + PLANNED_VERIFY_TOKENS[1] * spec.price_out) / 1e6
    mean_cost = sum(t["cost_counted"] for t in verify) / len(verify) if verify else 0.0
    ratio = mean_cost / planned
    res = {"model": model, "parse_rate": parse_rate, "accurate_flag_rate": flag_rate, "n_accurate_subclaims": len(sub),
           "mean_completion_tokens": mean_ct,
           "reasoning_tokens": reasoning, "cost_ratio_vs_plan": ratio, "n_traces": len(traces)}
    res["passed"] = bool(parse_rate >= 0.95 and len(sub) >= 30 and flag_rate is not None
                         and 0.03 <= flag_rate <= 0.60
                         and mean_ct <= 150 and reasoning == 0 and ratio <= 1.5)
    return res
