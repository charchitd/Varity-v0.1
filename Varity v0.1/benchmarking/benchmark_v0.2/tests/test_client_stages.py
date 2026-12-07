import asyncio
import json
from pathlib import Path

import pytest

from v02 import prompts as P
from v02 import run as R
from v02 import stages as S
from v02.client import BudgetExceeded, HttpxTransport, LLM, TransportError, load_key
from v02.mock import MockTransport

DATA = Path(__file__).resolve().parent.parent / "data"
GPT, QWEN = R.GPT, R.QWEN


def load(name):
    return [json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def subset():
    items = load("items.jsonl")
    w = [i for i in items if i["dataset"] == "wikibio"]
    return ([i for i in w if i["label"] == "factual"][:3] + [i for i in w if i["label"] == "hallucinated"][:3]
            + [i for i in items if i["dataset"] == "truthfulqa"][:4])


def mk(tmp_path, transport=None, **kw):
    t = transport or MockTransport()
    caps = kw.pop("group_caps", R.CAPS)
    return t, LLM(t, tmp_path, backoff=0.0, group_caps=caps, **kw)


def call_kw(i=0, **over):
    s, u, t = P.render_claim(f"claim {i}")
    kw = dict(group="g", stage="s", model=GPT, item_id=f"x{i}", k=0, system=s, user=u, template=t,
              max_tokens=40, temperature=0.0)
    kw.update(over)
    return kw


def test_resumable_and_never_rebilled(tmp_path):
    t, llm = mk(tmp_path)
    a = asyncio.run(llm.call(**call_kw()))
    b = asyncio.run(llm.call(**call_kw()))
    assert t.calls == 1 and a == b and len(llm.ledger.rows) == 1
    llm2 = LLM(t, tmp_path)
    assert llm2.spent() == pytest.approx(llm.spent()) and llm2.spent() > 0
    asyncio.run(llm2.call(**call_kw()))
    assert t.calls == 1


def test_global_abort_blocks_before_transport(tmp_path):
    t, llm = mk(tmp_path, abort_usd=1e-9)
    with pytest.raises(BudgetExceeded):
        asyncio.run(llm.call(**call_kw()))
    assert t.calls == 0


def test_group_cap_blocks(tmp_path):
    t, llm = mk(tmp_path, group_caps={"g": 1e-9})
    with pytest.raises(BudgetExceeded):
        asyncio.run(llm.call(**call_kw()))
    assert t.calls == 0


def test_concurrent_calls_cannot_overshoot_abort(tmp_path):
    t, llm = mk(tmp_path, abort_usd=1e-4)

    async def go():
        return await asyncio.gather(*(llm.call(**call_kw(i)) for i in range(60)), return_exceptions=True)

    res = asyncio.run(go())
    assert any(isinstance(r, BudgetExceeded) for r in res)
    assert llm.spent() <= 1e-4 and any(isinstance(r, dict) for r in res)


def test_retry_then_success_and_non_retryable(tmp_path):
    t, llm = mk(tmp_path, MockTransport(fail_first=2, fail_status=503))
    asyncio.run(llm.call(**call_kw()))
    assert t.calls == 3 and len(llm.ledger.rows) == 1
    t2, llm2 = mk(tmp_path / "b", MockTransport(fail_first=1, fail_status=401))
    with pytest.raises(TransportError) as e:
        asyncio.run(llm2.call(**call_kw()))
    assert t2.calls == 1 and "401" in str(e.value) and "openrouter" in str(e.value)


def test_cost_reconciliation_within_5_percent(tmp_path):
    _, llm = mk(tmp_path)
    for i in range(5):
        asyncio.run(llm.call(**call_kw(i)))
    assert llm.ledger.max_rel_diff() < 0.05


def test_trace_fields_and_prompt_hash(tmp_path):
    _, llm = mk(tmp_path)
    tr = asyncio.run(llm.call(**call_kw()))
    assert tr["prompt_hash"] == P.prompt_hashes()["VERIFY_USER_CLAIM"]
    assert tr["provider"] == "MockProvider" and tr["resp_model"] == GPT


def test_qwen_request_disables_reasoning(tmp_path):
    t, llm = mk(tmp_path)
    asyncio.run(llm.call(**call_kw(model=QWEN)))
    assert t.payloads[0]["reasoning"] == {"enabled": False}
    asyncio.run(llm.call(**call_kw(1)))
    assert "reasoning" not in t.payloads[1]
    assert t.payloads[0]["provider"] == {"order": ["Parasail"], "allow_fallbacks": False}
    assert t.payloads[1]["provider"] == {"order": ["OpenAI"], "allow_fallbacks": False}


def test_key_loader_and_no_key_exposure(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# OPENROUTER_API_KEY=old-commented\nOTHER=1\nOPENROUTER_API_KEY = sk-or-FAKE123\n", encoding="utf-8")
    key = load_key(env)
    assert key == "sk-or-FAKE123"
    assert key not in repr(HttpxTransport(key))
    import httpx

    class Resp:
        status_code = 401
        text = "unauthorized"

    class Fake:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, json=None, headers=None):
            return Resp()

    monkeypatch.setattr(httpx, "AsyncClient", Fake)
    with pytest.raises(TransportError) as e:
        asyncio.run(HttpxTransport(key).post({"model": GPT}))
    assert key not in str(e.value) and "401" in str(e.value) and "openrouter" in str(e.value)


def test_decompose_bins_frozen_and_verify_requires_bins(tmp_path):
    _, llm = mk(tmp_path, MockTransport(bad_sentence_rate=0.3))
    with pytest.raises(RuntimeError):
        asyncio.run(S.stage_verify_subclaims(llm, GPT, tmp_path, group="main_gpt4omini"))
    recs = asyncio.run(S.stage_decompose(llm, subset(), tmp_path))
    assert len(recs) == 6 and (tmp_path / "data" / "bins.json").exists()
    log = [json.loads(x) for x in (tmp_path / "results" / "run_log.jsonl").read_text().splitlines()]
    assert log[0]["event"] == "bins_frozen" and len(log[0]["sha256"]) == 64
    claims = [c for r in recs for c in r["claims"]]
    assert any(not c["valid"] for c in claims) and any(c["valid"] for c in claims)
    for c in claims:
        assert (c["sentence"] is None) == (not c["valid"]) and (c["annotation"] is None) == (not c["valid"])
    rows = asyncio.run(S.stage_verify_subclaims(llm, GPT, tmp_path, group="main_gpt4omini"))
    assert len(rows) == len(claims) and all(r["parse_ok"] for r in rows)


def test_table1_k5_ptrue_replay_and_resume(tmp_path):
    t, llm = mk(tmp_path)
    items = subset()
    rows = asyncio.run(S.stage_table1(llm, GPT, items, tmp_path, group="main_gpt4omini"))
    per_item = list((tmp_path / "results" / "traces" / "table1" / "gpt4omini").glob(f"{items[0]['id']}__k*.json"))
    assert len(per_item) == 5 and all(r["valid"] and r["ptrue_method"] == "logprob" for r in rows)
    n = t.calls
    again = asyncio.run(S.stage_table1(llm, GPT, items, tmp_path, group="main_gpt4omini"))
    assert t.calls == n and again == rows
    assert S.derive_table1(LLM(MockTransport(), tmp_path), GPT, items) == rows


def test_ptrue_falls_back_to_verbalized_without_logprobs(tmp_path):
    _, llm = mk(tmp_path, MockTransport(logprobs=False))
    rows = asyncio.run(S.stage_table1(llm, GPT, subset()[:3], tmp_path, group="main_gpt4omini"))
    assert all(r["ptrue_method"] == "verbalized" for r in rows)


def test_malformed_replies_counted_not_hidden(tmp_path):
    _, llm = mk(tmp_path, MockTransport(malformed_rate=0.6))
    rows = asyncio.run(S.stage_table1(llm, GPT, subset()[:6], tmp_path, group="main_gpt4omini"))
    assert any(r["n_parse_fail"] > 0 for r in rows)
    assert all(r["valid"] == (r["n_parse_fail"] <= 2) for r in rows)


def test_depth_d0_and_d2_traces(tmp_path):
    _, llm = mk(tmp_path)
    tqa = [i for i in subset() if i["dataset"] == "truthfulqa"]
    asyncio.run(S.stage_table1(llm, GPT, tqa, tmp_path, group="main_gpt4omini"))
    asyncio.run(S.stage_depth(llm, GPT, tqa))
    d2 = list((tmp_path / "results" / "traces" / "d2" / "gpt4omini").glob("*.json"))
    d0 = list((tmp_path / "results" / "traces" / "d0" / "gpt4omini").glob("*.json"))
    assert len(d2) == 5 * len(tqa) and len(d0) == len(tqa)


def test_pilot_gate_passes_and_catches_reasoning_tokens(tmp_path):
    pilot = load("pilot.jsonl")
    _, llm = mk(tmp_path)
    asyncio.run(S.run_pilot(llm, GPT, pilot, tmp_path))
    g = S.pilot_gate(llm, GPT, tmp_path)
    assert g["passed"], g
    _, llm_q = mk(tmp_path / "q", MockTransport(reasoning_tokens=20))
    asyncio.run(S.run_pilot(llm_q, QWEN, pilot, tmp_path / "q"))
    gq = S.pilot_gate(llm_q, QWEN, tmp_path / "q")
    assert not gq["passed"] and gq["reasoning_tokens"] > 0
    ids = {i["id"] for i in load("items.jsonl")}
    assert not ids & {i["id"] for i in pilot}


def test_probe_reports_logprobs_and_reasoning(tmp_path):
    _, llm = mk(tmp_path)
    r = asyncio.run(S.stage_probe(llm, GPT))
    assert r["logprobs_ok"] and r["verdict_parse_ok"] and r["reasoning_tokens"] == 0


def test_run_main_stops_on_group_cap_and_reports(tmp_path):
    caps = dict(R.CAPS)
    caps["main_gpt4omini"] = 1e-9
    _, llm = mk(tmp_path, group_caps=caps)
    st = asyncio.run(R.run_main(llm, tmp_path, subset(), [GPT]))
    assert any("stopped" in s for s in st["skipped"]) and GPT not in st["done"]


def test_full_mock_pipeline_within_budget_and_resumable(tmp_path):
    t, llm = mk(tmp_path)
    items = load("items.jsonl")
    st = asyncio.run(R.run_main(llm, tmp_path, items, [GPT, QWEN]))
    assert set(st["done"]) == {GPT, QWEN, "depth"} and st["spent_usd"] < R.ABORT
    assert llm.spent("main_gpt4omini") < R.CAPS["main_gpt4omini"]
    assert llm.spent("main_qwen36") < R.CAPS["main_qwen36"] and llm.spent("depth") < R.CAPS["depth"]
    assert llm.ledger.max_rel_diff() < 0.05
    n = t.calls
    asyncio.run(R.run_main(llm, tmp_path, items, [GPT, QWEN]))
    assert t.calls == n
