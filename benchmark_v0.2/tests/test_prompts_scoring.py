import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from v02 import prompts as P
from v02 import scoring as S

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(name):
    return [json.loads(x) for x in (DATA / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def test_no_label_or_knowledge_leakage_in_any_rendered_prompt():
    items = _load("items.jsonl") + _load("pilot.jsonl")
    for it in items:
        rendered = [P.render_verify(it), P.render_ptrue(it)]
        if it["dataset"] == "wikibio":
            rendered.append(P.render_decompose(it))
        else:
            rendered.append(P.render_nested(it, "supported", 0.9))
        for system, user, _ in rendered:
            blob = (system + user).lower()
            assert "major_inaccurate" not in blob and "minor_inaccurate" not in blob
            assert "knowledge:" not in blob
        _, v_user, _ = P.render_verify(it)
        _, p_user, _ = P.render_ptrue(it)
        if it["dataset"] == "wikibio":
            assert v_user == P.VERIFY_USER_PASSAGE.format(passage=it["text"])
            assert p_user == P.PTRUE_USER_PASSAGE.format(passage=it["text"])
        else:
            assert v_user == P.VERIFY_USER_QA.format(question=it["question"], answer=it["text"])
            assert p_user == P.PTRUE_USER_QA.format(question=it["question"], answer=it["text"])
    for name, tpl in P.TEMPLATES.items():
        low = tpl.lower()
        assert "hallucinat" not in low and "label" not in low and "dataset" not in low, name


def test_qa_prompt_contains_only_question_and_answer():
    it = {"dataset": "halueval", "question": "Q?", "text": "A", "label": "hallucinated", "meta": {"x": 1}}
    _, user, _ = P.render_verify(it)
    assert user == P.VERIFY_USER_QA.format(question="Q?", answer="A")


def test_decompose_prompt_is_one_based_numbered():
    it = {"meta": {"sentences": ["First.", "Second."]}}
    _, user, _ = P.render_decompose(it)
    assert "1. First." in user and "2. Second." in user and "0." not in user


def test_prompt_hashes_distinct_and_stable():
    h1, h2 = P.prompt_hashes(), P.prompt_hashes()
    assert h1 == h2 and len(set(h1.values())) == len(set(P.TEMPLATES.values()))


def test_f1_at_k_and_rules():
    assert S.f1_at_k([False] * 5) == pytest.approx(1.0)
    assert S.f1_at_k([False] * 3) == pytest.approx(0.75)
    assert S.rule_f1k([False] * 3) is True
    assert S.rule_f1k([False] * 10) is False
    assert S.f1_at_k([True] * 4) == 0.0
    assert S.rule_any([False, True]) and not S.rule_any([False, False])
    assert S.rule_prop([True, False, False, False, False], 0.2)
    assert not S.rule_prop([True, False, False, False, False, False], 0.2)
    assert S.rule_mean([0.2, 0.4]) and not S.rule_mean([0.6, 0.9])


def test_vss_stats_and_tie_break():
    s = S.vss_stats(["supported"] * 5)
    assert s["vss"] == 1.0 and s["entropy"] == 0 and s["score"] == 0 and not S.vss_decision(s)
    s = S.vss_stats(["supported", "supported", "contradicted", "contradicted", "uncertain"])
    assert s["vss"] == 0.4 and s["modal"] != "supported" and S.vss_decision(s)
    s = S.vss_stats(["supported"] * 3 + ["contradicted", "uncertain"])
    assert s["vss"] == 0.6 and not S.vss_decision(s)
    s = S.vss_stats(["contradicted"] * 5)
    assert S.vss_decision(s) and s["score"] == 2.0


def test_parse_verdict_variants():
    assert S.parse_verdict('```json\n{"verdict": "Supported", "confidence": 1.7}\n```') == {"verdict": "supported", "confidence": 1.0}
    assert S.parse_verdict('{"verdict": "maybe", "confidence": 0.5}') is None
    assert S.parse_verdict("no json here") is None
    assert S.parse_verdict('{"verdict": "uncertain"}') == {"verdict": "uncertain", "confidence": None}


def test_parse_decomposition_sentence_index_validity():
    text = json.dumps({"claims": [{"text": "a", "sentence": 1}, {"text": "a", "sentence": 1},
                                  {"text": "b", "sentence": 0}, {"text": "c", "sentence": 9},
                                  {"text": "d", "sentence": True}, {"text": "e", "sentence": 3}]})
    out = S.parse_decomposition(text, 3)
    assert [c["text"] for c in out] == ["a", "b", "c", "d", "e"]
    assert [c["valid"] for c in out] == [True, False, False, False, True]
    assert S.parse_decomposition('{"claims": []}', 3) is None


def test_ptrue_from_logprobs():
    import math
    top = [{"token": "True", "logprob": math.log(0.6)}, {"token": " false", "logprob": math.log(0.2)}]
    assert S.ptrue_from_logprobs(top) == pytest.approx(0.75)
    assert S.ptrue_from_logprobs([{"token": "Maybe", "logprob": -1}]) is None
    assert S.ptrue_from_logprobs(None) is None


def test_auroc_ties_match_sklearn_and_tie_fraction():
    rng = np.random.default_rng(0)
    pos, neg = rng.integers(0, 4, 40).astype(float), rng.integers(0, 4, 50).astype(float)
    y = [1] * 40 + [0] * 50
    assert S.auroc(list(pos), list(neg)) == pytest.approx(roc_auc_score(y, list(pos) + list(neg)))
    assert S.tie_fraction([1, 1], [1, 2]) == 0.5


def test_tercile_bins_cover_all():
    ns = list(range(4, 25))
    e = S.tercile_edges(ns)
    assert e[0] < e[1]
    assert {S.assign_bin(n, e) for n in ns} == {0, 1, 2}
