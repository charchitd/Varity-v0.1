"""CLI for v0.3. Live mode needs --confirm-live; default is the offline mock transport."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from v02.client import MODELS, HttpxTransport, LLM, load_key
from v02.mock import MockTransport
from v03 import ALL_MODELS, LLAMA
from v03 import stages as S

ABORT = 0.60
CAPS = {"probe": 0.02, "llama_k0": 0.12, "llama_k1": 0.12, "gpt4omini_k1": 0.10, "qwen36_k1": 0.12}


async def run_probe(llm: LLM, root: Path) -> dict:
    rows = await S.verify_pass(llm, LLAMA, root, group="probe", stage="verify_k0", k=0, temperature=0.0, limit=60)
    return S.probe_gate(rows)


async def run_main(llm: LLM, root: Path, models: list[str] | None = None) -> dict:
    models = models or ALL_MODELS
    status: dict = {}
    if LLAMA in models:
        await S.verify_pass(llm, LLAMA, root, group="llama_k0", stage="verify_k0", k=0, temperature=0.0)
        status["llama_k0"] = "done"
    for m in models:
        await S.verify_pass(llm, m, root, group=f"{MODELS[m].slug.replace('llama33', 'llama')}_k1",
                            stage="verify_k1", k=1, temperature=0.7)
        status[f"{MODELS[m].slug}_k1"] = "done"
    status["spent_usd"] = round(llm.spent(), 4)
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description="Varity v0.3 runner")
    ap.add_argument("--mode", choices=["mock", "live"], default="mock")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--stage", choices=["probe", "main"], required=True)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    a = ap.parse_args()
    if a.mode == "live" and not a.confirm_live:
        raise SystemExit("live mode needs --confirm-live")
    transport = (HttpxTransport(load_key(a.root.parent / "Benchmarking" / ".env")) if a.mode == "live"
                 else MockTransport())
    llm = LLM(transport, a.root, abort_usd=ABORT, group_caps=CAPS)
    res = asyncio.run(run_probe(llm, a.root) if a.stage == "probe" else run_main(llm, a.root))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
