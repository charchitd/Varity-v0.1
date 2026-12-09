"""Orchestrator and CLI. Live mode needs --confirm-live; the default is the offline mock transport."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from v02 import stages as S
from v02.client import MODELS, BudgetExceeded, HttpxTransport, LLM, load_key
from v02.mock import MockTransport

ABORT = 0.95
DEPTH_GATE = 0.80
GPT, QWEN = "openai/gpt-4o-mini", "qwen/qwen3.6-35b-a3b"
CAPS = {"pilot": 0.05, "decompose": 0.08, f"main_{MODELS[GPT].slug}": 0.30, f"main_{MODELS[QWEN].slug}": 0.30,
        "depth": 0.08}


async def run_probe_and_pilot(llm: LLM, items_root: Path, pilot_items: list[dict], models: list[str]) -> dict:
    """Probe each model, run the pilot, evaluate the pilot gate. Pilot items never overlap evaluated items."""
    out: dict = {"probe": {}, "pilot": {}}
    for m in models:
        out["probe"][m] = await S.stage_probe(llm, m)
    decomposed = False
    for m in models:
        await S.run_pilot(llm, m, pilot_items, items_root)
        decomposed = True
        out["pilot"][m] = S.pilot_gate(llm, m, items_root)
    out["passed"] = decomposed and all(g["passed"] for g in out["pilot"].values())
    return out


async def run_main(llm: LLM, root: Path, items: list[dict], models: list[str]) -> dict:
    """Decompose once, then per model sub-claim verification and Table 1; d=0/d=2 only if budget allows."""
    status: dict = {"skipped": [], "done": []}
    await S.stage_decompose(llm, items, root)
    for m in models:
        group = f"main_{MODELS[m].slug}"
        if llm.spent() + CAPS[group] > ABORT:
            status["skipped"].append(f"{m}: not run for budget")
            continue
        try:
            await S.stage_verify_subclaims(llm, m, root, group=group)
            await S.stage_table1(llm, m, items, root, group=group)
            status["done"].append(m)
        except BudgetExceeded as exc:
            status["skipped"].append(f"{m}: stopped ({exc})")
    if GPT in status["done"] and llm.spent() < DEPTH_GATE:
        tqa = [i for i in items if i["dataset"] == "truthfulqa"]
        try:
            await S.stage_depth(llm, GPT, tqa)
            status["done"].append("depth")
        except BudgetExceeded as exc:
            status["skipped"].append(f"depth: stopped ({exc})")
    else:
        status["skipped"].append("depth: gate not met or gpt-4o-mini incomplete")
    status["spent_usd"] = round(llm.spent(), 4)
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description="Varity v0.2 benchmark runner")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--confirm-live", action="store_true", help="required for any paid API call")
    ap.add_argument("--stage", choices=["pilot", "main"], required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    a = ap.parse_args()
    if a.mode == "live" and not a.confirm_live:
        raise SystemExit("live mode needs --confirm-live")
    if a.mode == "live":
        transport = HttpxTransport(load_key(a.root.parent / "Benchmarking" / ".env"))
    else:
        transport = MockTransport()
    llm = LLM(transport, a.root, abort_usd=ABORT, group_caps=CAPS)
    items = S.read_jsonl(a.root / "data" / "items.jsonl")
    models = [GPT, QWEN]
    if a.stage == "pilot":
        res = asyncio.run(run_probe_and_pilot(llm, a.root, S.read_jsonl(a.root / "data" / "pilot.jsonl"), models))
    else:
        res = asyncio.run(run_main(llm, a.root, items, models))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
