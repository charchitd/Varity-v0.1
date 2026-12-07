import asyncio
import json
from pathlib import Path

import numpy as np

import v03
from v02.client import LLM
from v02.mock import MockTransport
from v03 import ALL_MODELS
from v03 import analysis as A
from v03 import run as R
from v03 import stages as S

DATA = Path(__file__).resolve().parent.parent / "data" / "subclaims.jsonl"


def _setup(tmp_path, n=20):
    (tmp_path / "data").mkdir()
    rows = [json.loads(x) for x in DATA.read_text(encoding="utf-8").splitlines() if x.strip()]
    keep = [r for r in rows if r["ok"] and r["label"] == "factual"][:n] + \
           [r for r in rows if r["ok"] and r["label"] == "hallucinated"][:n]
    (tmp_path / "data" / "subclaims.jsonl").write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")


def test_fit_beta_recovers_compound_and_flat():
    rng = np.random.default_rng(0)
    n = np.tile(np.array(A.NS), 400)
    y = (rng.random(n.size) < 1 - 0.9 ** n).astype(int)
    assert abs(A.fit_beta(n, y) - 1.0) < 0.3
    assert abs(A.fit_beta(n, (rng.random(n.size) < 0.4).astype(int))) < 0.3
    assert A.fit_beta(n, np.ones(n.size, int)) is None


def test_outcome_categories_and_not_estimable():
    rng = np.random.default_rng(1)
    y = np.array([[int(rng.random() < 1 - 0.92 ** n) for n in A.NS] for _ in range(300)])
    assert A.prefix_fit(y, b=200)["outcome"] in {"SUPPORTED", "INCONCLUSIVE"}
    assert A.prefix_fit(np.ones((20, 4), int), b=50)["outcome"] == "NOT_ESTIMABLE"
    flat = np.array([[int(rng.random() < 0.5)] * 4 for _ in range(300)])
    assert A.prefix_fit(flat, b=200)["outcome"] == "REFUTED"


def test_probe_gate_logic():
    assert S.probe_gate([{"parse_ok": True, "provider": "Parasail"}] * 10)["pass"]
    assert not S.probe_gate([{"parse_ok": True, "provider": "Other"}] * 10)["pass"]
    assert not S.probe_gate([{"parse_ok": False, "provider": "Parasail"}] * 10)["pass"]


def test_end_to_end_mock_and_deterministic(tmp_path):
    _setup(tmp_path)
    llm = LLM(MockTransport(), tmp_path, abort_usd=R.ABORT, group_caps=R.CAPS)
    gate = asyncio.run(R.run_probe(llm, tmp_path))
    assert gate["n"] == 60 and gate["parse_rate"] >= 0.95
    st = asyncio.run(R.run_main(llm, tmp_path, [v03.LLAMA]))
    assert st["llama_k0"] == "done" and st["spent_usd"] > 0
    for m in (v03.GPT, v03.QWEN):
        asyncio.run(S.verify_pass(llm, m, tmp_path, group="gpt4omini_k1" if m == v03.GPT else "qwen36_k1",
                                  stage="verify_k0", k=0, temperature=0.0))
        asyncio.run(S.verify_pass(llm, m, tmp_path, group="gpt4omini_k1" if m == v03.GPT else "qwen36_k1",
                                  stage="verify_k1", k=1, temperature=0.7))
    k0 = {m: tmp_path / "results" / "derived" / f"verify_k0_{v03.MODELS[m].slug}.jsonl" for m in ALL_MODELS}
    res = A.run(tmp_path, ALL_MODELS, k0, b=100)
    first = (tmp_path / "results" / "analysis_v03.json").read_text(encoding="utf-8")
    A.run(tmp_path, ALL_MODELS, k0, b=100)
    assert (tmp_path / "results" / "analysis_v03.json").read_text(encoding="utf-8") == first
    for m in ALL_MODELS:
        blk = res["models"][m]
        assert blk["prefix"]["strict"]["outcome"] in {"SUPPORTED", "REFUTED", "INCONCLUSIVE", "NOT_ESTIMABLE"}
        assert blk["parse_rate"] > 0.9
        assert blk["passage_level"]["strict"]["false_flag_rate"] <= blk["passage_level"]["lenient"]["false_flag_rate"]
    assert (tmp_path / "figures" / "figure_1_prefix.pdf").stat().st_size > 1000
