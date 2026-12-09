"""Offline analysis: everything here is recomputed from results/traces and data/ only (see REPLICATION.md)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from v02 import scoring as S
from v02 import stages as ST
from v02 import stats as T
from v02.client import LLM, MODELS
from v02.mock import MockTransport

RULES_PROP = (0.2, 0.3, 0.4, 0.5)
THETAS = (0.5, 0.6, 0.7, 0.8)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def _rules(flags: list[bool], confs: list[float]) -> dict[str, tuple[bool, float] | None]:
    frac = sum(flags) / len(flags)
    out: dict[str, tuple[bool, float] | None] = {"any": (S.rule_any(flags), frac)}
    for tau in RULES_PROP:
        out[f"prop_{tau}"] = (S.rule_prop(flags, tau), frac)
    for th in THETAS:
        out[f"mean_{th}"] = (S.rule_mean(confs, th), 1 - float(np.mean(confs))) if confs else None
    f1 = S.f1_at_k(flags)
    out["f1at5"] = (S.rule_f1k(flags), 1 - f1)
    return out


def _passages(root: Path, llm: LLM, model: str, items: list[dict]) -> list[dict]:
    meta = {i["id"]: i for i in items if i["dataset"] == "wikibio"}
    out = []
    for rec in ST.read_jsonl(root / "data" / "subclaims.jsonl"):
        if not rec["ok"]:
            continue
        claims = []
        for c in rec["claims"]:
            p = ST._parsed_from_traces(llm, "verify_subclaim", model, c["cid"], 0)
            if p:
                claims.append({**p, "annotation": c["annotation"], "valid": c["valid"]})
        if claims:
            it = meta[rec["passage_id"]]
            out.append({"id": rec["passage_id"], "label": rec["label"], "claims": claims,
                        "n_minor": it["meta"]["n_minor"], "subset": it["meta"]["subset"],
                        "n_listed": rec["n_subclaims"]})
    return out


def _group_means(n: list[int], y: list[int], min_group: int = 5) -> list[tuple[float, float, int]]:
    order = np.argsort(n, kind="stable")
    n_a, y_a = np.asarray(n)[order], np.asarray(y, float)[order]
    groups, cur = [], []
    for v in sorted(set(n_a.tolist())):
        cur.extend(np.where(n_a == v)[0].tolist())
        if len(cur) >= min_group:
            groups.append(cur)
            cur = []
    if cur:
        groups[-1].extend(cur) if groups else groups.append(cur)
    return [(float(n_a[g].mean()), float(y_a[g].mean()), len(g)) for g in groups]


def aggregation(passages: list[dict], edges: list[int], hard: bool = False, scrub: bool = False) -> dict:
    """Rules x bins x fits for one model. `scrub` drops factual-passage claims from non-accurate sentences."""
    flag = S.flag_hard if hard else S.flag_subclaim
    rows = []
    for p in passages:
        cl = [c for c in p["claims"] if not scrub or (p["label"] == "hallucinated") or (c["valid"] and c["annotation"] == "accurate")]
        if p["label"] == "hallucinated" and scrub:
            cl = p["claims"]
        if not cl:
            continue
        flags = [flag(c["verdict"]) for c in cl]
        confs = [c["confidence"] for c in cl if c["confidence"] is not None]
        rows.append({"id": p["id"], "y": int(p["label"] == "hallucinated"), "n": len(cl), "flags": flags,
                     "rules": _rules(flags, confs), "n_minor": p["n_minor"], "subset": p["subset"]})
    res: dict = {"n_passages": len(rows), "rules": {}, "fits": {}}
    names = [r for r in rows[0]["rules"]] if rows else []
    spec_bin = lambda n: 0 if n <= 4 else (1 if n <= 9 else 2)  # noqa: E731
    for name in names:
        rr = [r for r in rows if r["rules"][name]]
        y = [r["y"] for r in rr]
        pred = [int(r["rules"][name][0]) for r in rr]
        entry = {"overall_f1": T.boot_f1(y, pred),
                 "auroc": T.boot_auroc([r["rules"][name][1] for r in rr if r["y"]],
                                       [r["rules"][name][1] for r in rr if not r["y"]], b=500)}
        for label, fn in (("tercile", lambda n: S.assign_bin(n, edges)), ("spec", spec_bin)):
            entry[label] = []
            for b in range(3):
                sel = [r for r in rr if fn(r["n"]) == b]
                counts = Counter(r["y"] for r in sel)
                f = T.boot_f1([r["y"] for r in sel], [int(r["rules"][name][0]) for r in sel], b=500)
                f["n_pos"], f["n_neg"] = counts[1], counts[0]
                f["descriptive_only"] = min(counts[1], counts[0]) < 10
                entry[label].append(f)
        fac = [r for r in rr if r["y"] == 0]
        if len(fac) >= 8:
            nn, yy = [r["n"] for r in fac], [int(r["rules"][name][0]) for r in fac]
            fit = T.cloglog_fit(nn, yy)
            fit["r2_descriptive"] = T.grouped_r2(nn, yy, fit["p_hat"])
            fit["group_means"] = _group_means(nn, yy)
            res["fits"][name] = fit
        res["rules"][name] = entry
    fac_all = [r for r in rows if r["y"] == 0]
    if fac_all:
        res["dispersion"] = T.dispersion_test([sum(r["flags"]) for r in fac_all], [r["n"] for r in fac_all])
        others = {k: v for k, v in res["fits"].items() if k.startswith("prop_") or k == "mean_0.5"}
        if "any" in res["fits"]:
            res["outcome"] = T.outcome(res["fits"]["any"], others)
        res["confound_p_minor_by_bin"] = [
            {"bin": b, "n": len(s), "p_minor": float(np.mean([r["n_minor"] > 0 for r in s])) if s else None}
            for b in range(3) for s in [[r for r in fac_all if S.assign_bin(r["n"], edges) == b]]]
        clean = [r for r in fac_all if r["n_minor"] == 0]
        res["clean_factual"] = {name: {"n": len(clean), "fp": sum(int(r["rules"][name][0]) for r in clean if r["rules"][name]),
                                       "ci": T.exact_ci(sum(int(r["rules"][name][0]) for r in clean if r["rules"][name]), len(clean))}
                                for name in names if clean}
    return res


def table1(rows_by_ds: dict[str, list[dict]], items_by_id: dict[str, dict]) -> dict:
    out: dict = {}
    for ds, rows in rows_by_ds.items():
        rows = [r for r in rows if r["valid"]]
        y = [int(r["label"] == "hallucinated") for r in rows]
        scores = {"VSS": [r["score"] for r in rows], "SC-YN": [r["sc_yn"] for r in rows],
                  "P(True)": [None if r["ptrue"] is None else 1 - r["ptrue"] for r in rows],
                  "mean-conf": [None if r["mean_conf"] is None else 1 - r["mean_conf"] for r in rows]}
        if ds != "wikibio":
            scores["answer-length"] = [float(len(items_by_id[r["id"]]["text"].split())) for r in rows]
        decisions = {"VSS": [int(r["decision"]) for r in rows], "SC-YN": [int(r["sc_yn"] >= 0.4) for r in rows],
                     "P(True)": [None if s is None else int(s >= 0.5) for s in scores["P(True)"]]}
        ent: dict = {"n": len(rows), "n_invalid": len(rows_by_ds[ds]) - len(rows)}
        for name, sc in scores.items():
            idx = [i for i, s in enumerate(sc) if s is not None]
            pos = [sc[i] for i in idx if y[i]]
            neg = [sc[i] for i in idx if not y[i]]
            ent[name] = {**T.boot_auroc(pos, neg), "tie_fraction": S.tie_fraction(pos, neg) if pos and neg else None,
                         "distinct": len(set(sc[i] for i in idx))}
            if name in decisions:
                di = [i for i in idx if decisions[name][i] is not None]
                ent[name]["f1"] = T.boot_f1([y[i] for i in di], [decisions[name][i] for i in di])
        ent["vss_histogram"] = dict(Counter(round(r["vss"], 1) for r in rows))
        corr = {k: [(d == t) if d is not None else False for d, t in zip(v, y)] for k, v in decisions.items()}
        ent["mcnemar"] = {"VSS_vs_SC-YN": T.mcnemar_exact(corr["VSS"], corr["SC-YN"]),
                          "VSS_vs_P(True)": T.mcnemar_exact(corr["VSS"], corr["P(True)"])}
        # self-consistent errors (Tan et al.): hallucinated items with VSS >= 0.8 plus all factual items
        s_err = [i for i, r in enumerate(rows) if y[i] and r["vss"] >= 0.8]
        keep = [i for i in range(len(rows)) if (not y[i]) or i in set(s_err)]
        n_hall = sum(y)
        sub = {"rate": len(s_err) / n_hall if n_hall else None, "n_err": len(s_err)}
        for name in ("VSS", "SC-YN", "P(True)"):
            idx = [i for i in keep if scores[name][i] is not None]
            sub[name] = T.boot_auroc([scores[name][i] for i in idx if y[i]], [scores[name][i] for i in idx if not y[i]])
        ent["self_consistent"] = sub
        out[ds] = ent
    return out


def depth(llm: LLM, model: str, items: list[dict], t1_rows: list[dict]) -> dict | None:
    tqa = [i for i in items if i["dataset"] == "truthfulqa"]
    if not ST._load_trace(llm, "d0", model, tqa[0]["id"], 0):
        return None
    t1 = {r["id"]: r for r in t1_rows}
    ok_ids, dec = [], {"d0": [], "d1": [], "d2": []}
    for it in tqa:
        d0 = ST._parsed_from_traces(llm, "d0", model, it["id"], 0)
        d2 = [ST._parsed_from_traces(llm, "d2", model, it["id"], k) for k in range(ST.K)]
        d2 = [p["verdict"] for p in d2 if p]
        if not d0 or not t1[it["id"]]["valid"] or len(d2) < 3:
            continue
        ok_ids.append(it)
        dec["d0"].append(d0["verdict"] != "supported")
        dec["d1"].append(bool(t1[it["id"]]["decision"]))
        dec["d2"].append(S.vss_decision(S.vss_stats(d2)))
    y = [it["label"] == "hallucinated" for it in ok_ids]
    corr = {k: [d == t for d, t in zip(v, y)] for k, v in dec.items()}
    res: dict = {"n": len(ok_ids)}
    for a, b in (("d0", "d1"), ("d1", "d2")):
        res[f"{a}_to_{b}"] = {"correct_to_incorrect": sum(1 for x, z in zip(corr[a], corr[b]) if x and not z),
                              "incorrect_to_correct": sum(1 for x, z in zip(corr[a], corr[b]) if z and not x),
                              "mcnemar": T.mcnemar_exact(corr[a], corr[b])}
    ids = {it["id"] for it in ok_ids}
    for d, stage in (("d0", "d0"), ("d1", "table1"), ("d2", "d2")):
        cost = 0.0
        for it in ids:
            for k in range(ST.K if stage != "d0" else 1):
                for retry in (0, 1):
                    tr = ST._load_trace(llm, stage, model, it, k, retry)
                    cost += tr["cost_counted"] if tr else 0.0
        tp = sum(1 for dd, t in zip(dec[d], y) if dd and t)
        res[f"{d}_cost_usd"], res[f"{d}_true_positives"] = cost, tp
        res[f"{d}_cost_per_tp"] = cost / tp if tp else None
    return res


def make_figures(out: dict, root: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    models = list(out["models"])
    fig, axes = plt.subplots(2, len(models), figsize=(5.5 * len(models), 7), squeeze=False)
    for j, m in enumerate(models):
        agg = out["models"][m]["aggregation"]["primary"]["pooled"]
        ax = axes[0][j]
        for name, fit in agg["fits"].items():
            if name in ("any", "prop_0.3", "mean_0.5", "f1at5"):
                g = fit["group_means"]
                ax.plot([x[0] for x in g], [x[1] for x in g], "o-", label=name, alpha=0.8)
        if "any" in agg["fits"]:
            xs = np.linspace(2, max(x[0] for x in agg["fits"]["any"]["group_means"]) + 2, 50)
            ax.plot(xs, 1 - (1 - agg["fits"]["any"]["p_hat"]) ** xs, "k--", label="1-(1-p)^n fit (any)")
        ax.set(title=f"{m}: false-flag rate, factual passages", xlabel="sub-claims n", ylabel="P(passage flagged)", ylim=(-0.02, 1.02))
        ax.legend(fontsize=7)
        ax = axes[1][j]
        for k, name in enumerate(("any", "prop_0.3", "mean_0.5", "f1at5")):
            f = agg["rules"].get(name, {}).get("tercile", [])
            xs = np.arange(len(f)) + 0.2 * k
            vals = [x["f1"] or 0 for x in f]
            err = [[(x["f1"] or 0) - (x["lo"] or 0) for x in f], [(x["hi"] or 0) - (x["f1"] or 0) for x in f]]
            ax.bar(xs, vals, width=0.2, yerr=err, label=name, capsize=2)
        ax.set(title="F1 by sub-claim tercile (95% CI)", xlabel="bin (short to long)", ylabel="F1")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_1_aggregation.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    labels, full, sub, e1, e2 = [], [], [], [], []
    for m in models:
        for ds, ent in out["models"][m]["table1"].items():
            a, s = ent["VSS"], ent["self_consistent"]["VSS"]
            if a["auroc"] is None or s["auroc"] is None:
                continue
            labels.append(f"{MODELS[m].slug}\n{ds}")
            full.append(a["auroc"])
            sub.append(s["auroc"])
            e1.append(a["auroc"] - a["lo"])
            e2.append(s["auroc"] - s["lo"])
    x = np.arange(len(labels))
    ax.bar(x - 0.2, full, 0.4, yerr=e1, label="all items", capsize=2)
    ax.bar(x + 0.2, sub, 0.4, yerr=e2, label="self-consistent-error subset", capsize=2)
    ax.axhline(0.5, color="k", ls=":")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set(ylabel="VSS AUROC", ylim=(0, 1.05))
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "figure_2_selfconsistent.pdf")
    plt.close(fig)

    dep = next((out["models"][m]["depth"] for m in models if out["models"][m].get("depth")), None)
    if dep:
        fig, ax = plt.subplots(figsize=(5, 4))
        for i, key in enumerate(("d0_to_d1", "d1_to_d2")):
            ax.bar(i - 0.2, dep[key]["correct_to_incorrect"], 0.4, color="C3", label="correct to incorrect" if i == 0 else None)
            ax.bar(i + 0.2, dep[key]["incorrect_to_correct"], 0.4, color="C2", label="incorrect to correct" if i == 0 else None)
        ax.set_xticks([0, 1], ["d0 to d1", "d1 to d2"])
        ax.set(ylabel="items (TruthfulQA)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "figure_3_depth.pdf")
        plt.close(fig)


def _fmt(ci: dict | None, key: str = "auroc") -> str:
    if not ci or ci.get(key) is None:
        return "--"
    return f"{ci[key]:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}]"


def make_tables(out: dict, root: Path) -> None:
    d = root / "tables"
    d.mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{lllccc}", r"Model & Dataset & Detector & AUROC [95\% CI] & F1 [95\% CI] & tied pairs \\ \hline"]
    for m, mv in out["models"].items():
        for ds, ent in mv["table1"].items():
            for det in ("VSS", "SC-YN", "P(True)", "mean-conf", "answer-length"):
                if det in ent:
                    e = ent[det]
                    tf = "--" if e.get("tie_fraction") is None else f"{e['tie_fraction']:.2f}"
                    lines.append(f"{MODELS[m].slug} & {ds} & {det} & {_fmt(e)} & {_fmt(e.get('f1'), 'f1')} & {tf} \\\\")
    lines.append(r"\end{tabular}")
    (d / "table_1_detectors.tex").write_text("\n".join(lines), encoding="utf-8")
    lines = [r"\begin{tabular}{lllccc}", r"Model & Rule & Overall F1 & bin 1 & bin 2 & bin 3 \\ \hline"]
    for m, mv in out["models"].items():
        agg = mv["aggregation"]["primary"]["pooled"]
        for name in ("any", "prop_0.2", "prop_0.3", "prop_0.4", "prop_0.5", "mean_0.5", "f1at5"):
            if name in agg["rules"]:
                e = agg["rules"][name]
                cells = [_fmt(b, "f1") + ("*" if b.get("descriptive_only") else "") for b in e["tercile"]]
                lines.append(f"{MODELS[m].slug} & {name} & {_fmt(e['overall_f1'], 'f1')} & " + " & ".join(cells) + r" \\")
    lines.append(r"\end{tabular}")
    (d / "table_2_aggregation.tex").write_text("\n".join(lines), encoding="utf-8")


def run(root: Path, models: list[str]) -> dict:
    items = ST.read_jsonl(root / "data" / "items.jsonl")
    by_id = {i["id"]: i for i in items}
    llm = LLM(MockTransport(), root)
    edges = json.loads((root / "data" / "bins.json").read_text(encoding="utf-8"))["edges"]
    out: dict = {"seed": T.SEED, "bin_edges": edges, "models": {}}
    for m in models:
        rows = ST.derive_table1(llm, m, items)
        by_ds: dict[str, list[dict]] = {}
        for r in rows:
            by_ds.setdefault(r["dataset"], []).append(r)
        passages = _passages(root, llm, m, items)
        prim50 = [p for p in passages if p["subset"] == "primary50"]
        agg = {}
        for flagdef, hard in (("primary", False), ("contradicted_only", True)):
            agg[flagdef] = {"pooled": aggregation(passages, edges, hard=hard),
                            "primary50": aggregation(prim50, edges, hard=hard),
                            "scrubbed_pooled": aggregation(passages, edges, hard=hard, scrub=True)}
        invalid = [c for p in passages if p["label"] == "factual" for c in p["claims"] if not c["valid"]]
        total = sum(len(p["claims"]) for p in passages if p["label"] == "factual")
        out["models"][m] = {"table1": table1(by_ds, by_id), "aggregation": agg,
                            "factual_invalid_sentence_index_share": len(invalid) / total if total else None,
                            "depth": depth(llm, m, items, rows) if m == "openai/gpt-4o-mini" else None}
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "analysis.json").write_text(json.dumps(out, indent=1, default=_jsonable), encoding="utf-8")
    make_tables(out, root)
    make_figures(out, root)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Recompute every table and figure from traces")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    a = ap.parse_args()
    out = run(a.root, ["openai/gpt-4o-mini", "qwen/qwen3.6-35b-a3b"])
    for m, v in out["models"].items():
        print(m, "outcome:", v["aggregation"]["primary"]["pooled"].get("outcome"))


if __name__ == "__main__":
    main()
