import asyncio
import json
from pathlib import Path

from v02 import analysis as A
from v02 import run as R
from v02.client import LLM
from v02.mock import MockTransport

DATA = Path(__file__).resolve().parent.parent / "data"


def _subset():
    items = [json.loads(x) for x in (DATA / "items.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pick = []
    for ds, k in (("wikibio", 30), ("truthfulqa", 10), ("halueval", 10)):
        for lab in ("factual", "hallucinated"):
            pick += [i for i in items if i["dataset"] == ds and i["label"] == lab][:k]
    return pick


def test_analysis_end_to_end_on_mock_and_deterministic(tmp_path):
    items = _subset()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items), encoding="utf-8")
    llm = LLM(MockTransport(), tmp_path, group_caps=R.CAPS)
    st = asyncio.run(R.run_main(llm, tmp_path, items, [R.GPT, R.QWEN]))
    assert set(st["done"]) == {R.GPT, R.QWEN, "depth"}
    models = [R.GPT, R.QWEN]
    out1 = A.run(tmp_path, models)
    first = (tmp_path / "results" / "analysis.json").read_text(encoding="utf-8")
    A.run(tmp_path, models)
    assert (tmp_path / "results" / "analysis.json").read_text(encoding="utf-8") == first
    for f in ("figure_1_aggregation.pdf", "figure_2_selfconsistent.pdf", "figure_3_depth.pdf"):
        assert (tmp_path / "figures" / f).stat().st_size > 1000
    for f in ("table_1_detectors.tex", "table_2_aggregation.tex"):
        assert "tabular" in (tmp_path / "tables" / f).read_text(encoding="utf-8")
    for m in models:
        mv = out1["models"][m]
        pooled = mv["aggregation"]["primary"]["pooled"]
        assert pooled["outcome"] in {"SUPPORTED", "PARTIAL", "REFUTED", "INCONCLUSIVE"}
        assert set(pooled["rules"]) >= {"any", "prop_0.2", "mean_0.5", "f1at5"}
        assert pooled["dispersion"]["df"] > 0 and len(pooled["confound_p_minor_by_bin"]) == 3
        assert mv["aggregation"]["contradicted_only"]["scrubbed_pooled"]["n_passages"] > 0
        assert {"VSS", "SC-YN", "P(True)", "answer-length"} <= set(mv["table1"]["truthfulqa"])
        assert "wikibio" in mv["table1"] and "answer-length" not in mv["table1"]["wikibio"]
        assert mv["table1"]["truthfulqa"]["self_consistent"]["rate"] is not None
    d = out1["models"][R.GPT]["depth"]
    assert d["n"] > 0 and "d1_to_d2" in d and d["d2_cost_usd"] > 0
