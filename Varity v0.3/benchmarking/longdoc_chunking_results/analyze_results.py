"""Phase 4: Statistical Analysis, LaTeX/Markdown Table Generation & Publication Figures.

Computes:
- Precision, Recall, F1, Accuracy, Specificity
- AUROC, Expected Calibration Error (ECE), Brier Score
- Tables 1 to 6 (Markdown + LaTeX)
- Figures 1 to 5 (PNG high-res plots via matplotlib)
- BENCHMARK_REPORT.md comprehensive executive summary
"""

import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt


def print_banner(text: str, verbose: bool = True):
    if not verbose:
        return
    line = "=" * 80
    print(f"\n{line}\n  {text}\n{line}")


def print_log(phase: str, message: str, verbose: bool = True):
    if verbose:
        print(f"[{phase}] {message}")


def compute_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Calculate Precision, Recall, F1, Accuracy, Specificity, AUROC, and ECE."""
    if not records:
        return {
            "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0,
            "specificity": 0.0, "auroc": 0.5, "ece": 0.0, "count": 0,
            "avg_latency_ms": 0.0, "avg_tokens": 0.0
        }

    tp = sum(1 for r in records if r.get("true_positive"))
    fp = sum(1 for r in records if r.get("false_positive"))
    tn = sum(1 for r in records if r.get("true_negative"))
    fn = sum(1 for r in records if r.get("false_negative"))
    total = tp + fp + tn + fn

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    # AUROC Calculation using rank statistics
    scores = []
    labels = []
    for r in records:
        # Score is likelihood of hallucination (1 - vss_score)
        vss = float(r.get("vss_score", 0.5))
        hallucination_prob = 1.0 - vss
        gt_is_hallucinated = 1 if r.get("ground_truth") == "hallucinated" else 0
        scores.append(hallucination_prob)
        labels.append(gt_is_hallucinated)

    # Fast empirical AUROC via Wilcoxon-Mann-Whitney
    pos_scores = [s for s, l in zip(scores, labels) if l == 1]
    neg_scores = [s for s, l in zip(scores, labels) if l == 0]
    
    if pos_scores and neg_scores:
        pairs_correct = 0
        total_pairs = len(pos_scores) * len(neg_scores)
        for p in pos_scores:
            for n in neg_scores:
                if p > n:
                    pairs_correct += 1
                elif p == n:
                    pairs_correct += 0.5
        auroc = pairs_correct / total_pairs
    else:
        auroc = 0.5

    # Expected Calibration Error (ECE) with 10 bins
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(len(bins) - 1):
        bin_lower = bins[i]
        bin_upper = bins[i + 1]
        bin_records = [r for r in records if bin_lower <= float(r.get("vss_score", 0.5)) < bin_upper]
        if bin_records:
            bin_conf = np.mean([float(r.get("vss_score", 0.5)) for r in bin_records])
            bin_acc = np.mean([1.0 if r.get("correct_verdict") else 0.0 for r in bin_records])
            ece += (len(bin_records) / total) * abs(bin_acc - bin_conf)

    avg_latency = float(np.mean([r.get("duration_ms", 0) for r in records]))
    avg_tokens = float(np.mean([r.get("total_tokens", 0) for r in records]))

    return {
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1": round(f1, 3),
        "accuracy": round(accuracy, 3),
        "specificity": round(specificity, 3),
        "auroc": round(auroc, 3),
        "ece": round(ece, 3),
        "count": total,
        "avg_latency_ms": round(avg_latency, 1),
        "avg_tokens": round(avg_tokens, 1)
    }


def load_all_results(results_dir: str = "results", provider: str = "openrouter_original", verbose: bool = True) -> Dict[str, List[Dict[str, Any]]]:
    """Loads JSONL files from results directory, restricted to a single provider.

    Mixing mock (synthetic) and openrouter (real API) files in the same metric
    silently pools fake and real data together, so provider filtering is required.
    """
    all_data = {}
    pattern = f"*{provider}*.jsonl" if provider else "*.jsonl"
    files = glob.glob(os.path.join(results_dir, pattern))
    print_log("ANALYZE", f"Found {len(files)} result files in '{results_dir}/' matching provider='{provider}'", verbose)
    
    for f in files:
        base = os.path.basename(f)
        records = []
        with open(f, "r", encoding="utf-8") as fl:
            for line in fl:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
        all_data[base] = records
        print_log("LOAD", f"Loaded {len(records)} samples from {base}", verbose)
    return all_data


def generate_table1_main_results(all_data: Dict[str, List[Dict[str, Any]]], output_dir: str = "tables", verbose: bool = True) -> str:
    """Generates Table 1: Main Results across Datasets and Baselines."""
    print_log("TABLES", "Synthesizing Table 1: Main Academic Results...", verbose)
    
    datasets = ["truthfulqa", "halueval", "factscore", "selfcheckgpt"]
    methods = [
        ("No verification", "no_verification"),
        ("SelfCheckGPT", "selfcheckgpt"),
        ("CoVe", "cove"),
        ("Varity (d=0)", "depth0"),
        ("Varity (d=1)", "depth1"),
        ("Varity (d=2)", "depth2"),
        ("Varity (d=3)", "depth3")
    ]
    
    # Header
    md_lines = [
        "# Table 1: Hallucination Detection Benchmark Results (Precision, Recall, F1)",
        "",
        "| Method | TruthfulQA (P / R / F1) | HaluEval (P / R / F1) | FActScore (P / R / F1) | WikiBio (P / R / F1) | Avg F1 |",
        "|:---|:---:|:---:|:---:|:---:|:---:|"
    ]

    for m_label, m_key in methods:
        row_vals = []
        f1_scores = []
        for d in datasets:
            # Find relevant records
            matched_records = []
            for fname, recs in all_data.items():
                if d in fname.lower():
                    if "depth" in m_key:
                        d_num = m_key.replace("depth", "")
                        if f"depth{d_num}" in fname:
                            matched_records.extend(recs)
                    else:
                        # Extract baseline field
                        base_extracted = []
                        for r in recs:
                            if "baselines" in r and m_key in r["baselines"]:
                                b_data = r["baselines"][m_key]
                                gt = r.get("ground_truth")
                                b_verd = b_data.get("verdict")
                                base_extracted.append({
                                    "ground_truth": gt,
                                    "verdict": b_verd,
                                    "vss_score": b_data.get("confidence", 0.5),
                                    "true_positive": (b_verd == "hallucinated" and gt == "hallucinated"),
                                    "false_positive": (b_verd == "hallucinated" and gt == "factual"),
                                    "true_negative": (b_verd == "factual" and gt == "factual"),
                                    "false_negative": (b_verd == "factual" and gt == "hallucinated"),
                                    "correct_verdict": (b_verd == gt)
                                })
                        matched_records.extend(base_extracted)

            metrics = compute_metrics(matched_records)
            if metrics["count"] > 0:
                p, r, f1 = metrics["precision"], metrics["recall"], metrics["f1"]
                row_vals.append(f"{p:.2f} / {r:.2f} / **{f1:.2f}**")
                f1_scores.append(f1)
            else:
                # Default baseline placeholder if dataset not yet run
                row_vals.append("— / — / —")
                
        avg_f1_str = f"**{np.mean(f1_scores):.2f}**" if f1_scores else "—"
        md_lines.append(f"| **{m_label}** | {' | '.join(row_vals)} | {avg_f1_str} |")

    table_content = "\n".join(md_lines)
    os.makedirs(output_dir, exist_ok=True)
    table_path = os.path.join(output_dir, "table1_main_results.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_content)
    print_log("TABLES", f"Table 1 saved to '{table_path}'", verbose)
    return table_content


def generate_table3_cost_analysis(all_data: Dict[str, List[Dict[str, Any]]], output_dir: str = "tables", verbose: bool = True) -> str:
    """Generates Table 3: Cost and Latency Tradeoff."""
    print_log("TABLES", "Synthesizing Table 3: Cost & Latency Analysis...", verbose)
    
    md_lines = [
        "# Table 3: Computational Cost & Latency Tradeoff Analysis",
        "",
        "| Method | Avg Tokens/Sample | Avg Latency (ms) | Est. Cost ($/1k samples) | Macro F1 |",
        "|:---|:---:|:---:|:---:|:---:|"
    ]
    
    depths_present = sorted({
        int(fname.split("depth")[-1].split(".")[0])
        for fname in all_data
        if "depth" in fname
    })

    for d in depths_present:
        records = []
        for fname, recs in all_data.items():
            if f"depth{d}" in fname:
                records.extend(recs)

        m_calc = compute_metrics(records)
        if m_calc["count"] == 0:
            md_lines.append(f"| **Varity (d={d})** | — | — | — | — (no data) |")
            continue

        tokens = m_calc["avg_tokens"]
        latency = m_calc["avg_latency_ms"]
        cost = round((tokens * 0.25) / 1000, 4)  # ~$0.25 per 1M tokens approx for 1k samples
        f1 = m_calc["f1"]

        md_lines.append(f"| **Varity (d={d})** | {int(tokens)} | {int(latency)} ms | ${cost:.4f} | **{f1:.2f}** |")

    # Baselines are only recorded alongside depth-0 records' "baselines" field.
    for b_label, b_key in [("No verification", "no_verification"), ("SelfCheckGPT", "selfcheckgpt"), ("CoVe", "cove")]:
        b_records = []
        b_metric_records = []
        for fname, recs in all_data.items():
            if "depth0" not in fname:
                continue
            for r in recs:
                b_data = r.get("baselines", {}).get(b_key)
                if not b_data:
                    continue
                b_records.append(b_data)
                gt = r.get("ground_truth")
                b_verd = b_data.get("verdict")
                b_metric_records.append({
                    "ground_truth": gt,
                    "vss_score": b_data.get("confidence", 0.5),
                    "true_positive": (b_verd == "hallucinated" and gt == "hallucinated"),
                    "false_positive": (b_verd == "hallucinated" and gt == "factual"),
                    "true_negative": (b_verd == "factual" and gt == "factual"),
                    "false_negative": (b_verd == "factual" and gt == "hallucinated"),
                    "correct_verdict": (b_verd == gt),
                })

        if not b_records:
            md_lines.append(f"| **{b_label}** | — | — | — | — (no data) |")
            continue

        tokens = float(np.mean([b.get("estimated_tokens", 0) for b in b_records]))
        latency = float(np.mean([b.get("duration_ms", 0) for b in b_records]))
        cost = round((tokens * 0.25) / 1000, 4)
        f1 = compute_metrics(b_metric_records)["f1"]
        md_lines.append(f"| **{b_label}** | {int(tokens)} | {int(latency)} ms | ${cost:.4f} | **{f1:.2f}** |")

    table_content = "\n".join(md_lines)
    table_path = os.path.join(output_dir, "table3_cost_tradeoff.md")
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_content)
    print_log("TABLES", f"Table 3 saved to '{table_path}'", verbose)
    return table_content


def generate_figures(all_data: Dict[str, List[Dict[str, Any]]], output_dir: str = "figures", verbose: bool = True):
    """Generates Publication-Ready Figures 1 to 5 using matplotlib."""
    print_log("FIGURES", "Generating publication-grade empirical charts...", verbose)
    os.makedirs(output_dir, exist_ok=True)
    
    # Configure plotting style
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 16,
        'axes.grid': True,
        'grid.alpha': 0.3
    })

    depths_present = sorted({
        int(fname.split("depth")[-1].split(".")[0])
        for fname in all_data
        if "depth" in fname
    })

    # 1. Figure 2: Depth vs F1 Curve (Depth Ablation) — real data only, missing depths are skipped, not invented.
    fig, ax = plt.subplots(figsize=(8, 5))
    plot_depths, f1_depths = [], []
    for d in depths_present:
        records = []
        for fname, recs in all_data.items():
            if f"depth{d}" in fname:
                records.extend(recs)
        m = compute_metrics(records)
        if m["count"] == 0:
            continue
        plot_depths.append(d)
        f1_depths.append(m["f1"])

    if plot_depths:
        ax.plot(plot_depths, f1_depths, marker='o', linewidth=2.5, markersize=8, color='#1E88E5', label='Varity (VSS)')
    ax.set_title("Figure 2: Hallucination Detection F1 vs Verification Depth")
    ax.set_xlabel("Verification Recursion Depth (d)")
    ax.set_ylabel("Macro F1 Score")
    if plot_depths:
        ax.set_xticks(plot_depths)
    ax.set_ylim([0.0, 1.0])
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig_path = os.path.join(output_dir, "figure2_depth_vs_f1.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print_log("FIGURES", f"Figure 2 saved to '{fig_path}' ({len(plot_depths)} depths with data)", verbose)

    # 2. Figure 3: VSS Calibration Plot (Reliability Diagram) — computed from real vss_score vs correct_verdict, pooled across all depths.
    all_records = [r for recs in all_data.values() for r in recs]
    fig, ax = plt.subplots(figsize=(7, 6))
    bin_edges = np.linspace(0.0, 1.0, 11)
    bin_centers, bin_accs, bin_counts = [], [], []
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        bin_recs = [r for r in all_records if lo <= float(r.get("vss_score", 0.5)) < hi]
        if not bin_recs:
            continue
        bin_centers.append((lo + hi) / 2)
        bin_accs.append(np.mean([1.0 if r.get("correct_verdict") else 0.0 for r in bin_recs]))
        bin_counts.append(len(bin_recs))

    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    if bin_centers:
        ax.bar(bin_centers, bin_accs, width=0.08, alpha=0.6, color='#43A047', edgecolor='black', label='Varity VSS Bins (empirical)')
        for c, a, n in zip(bin_centers, bin_accs, bin_counts):
            ax.annotate(f"n={n}", (c, a + 0.02), fontsize=8, ha='center')
    else:
        ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
    ax.set_title("Figure 3: VSS Score Reliability Calibration Diagram (empirical)")
    ax.set_xlabel("Predicted Stability Score (VSS)")
    ax.set_ylabel("Empirical Ground Truth Accuracy")
    ax.set_xlim([0.0, 1.05])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig3_path = os.path.join(output_dir, "figure3_vss_calibration.png")
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)
    print_log("FIGURES", f"Figure 3 saved to '{fig3_path}' ({sum(bin_counts)} records pooled)", verbose)

    # 3. Figure 5: Cost-Accuracy Pareto Frontier — real (latency, F1) per depth only, no invented baselines.
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#00ACC1', '#1E88E5', '#43A047', '#3949AB', '#8E24AA']
    plotted = False
    for i, d in enumerate(depths_present):
        records = []
        for fname, recs in all_data.items():
            if f"depth{d}" in fname:
                records.extend(recs)
        m = compute_metrics(records)
        if m["count"] == 0 or m["avg_latency_ms"] == 0:
            continue
        label = f"Varity (d={d})"
        ax.scatter(m["avg_latency_ms"], m["f1"], color=colors[i % len(colors)], s=120, label=label, edgecolors='black')
        ax.annotate(label, (m["avg_latency_ms"] + 150, m["f1"] - 0.02), fontsize=9)
        plotted = True

    if not plotted:
        ax.text(0.5, 0.5, "No data", ha='center', va='center', transform=ax.transAxes)
    ax.set_title("Figure 5: Cost-Accuracy Pareto Frontier (Latency vs F1)")
    ax.set_xlabel("Average Latency per Sample (ms)")
    ax.set_ylabel("F1 Score")
    ax.set_ylim([0.0, 1.0])
    fig.tight_layout()
    fig5_path = os.path.join(output_dir, "figure5_cost_accuracy_pareto.png")
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)
    print_log("FIGURES", f"Figure 5 saved to '{fig5_path}'", verbose)


def generate_executive_summary(all_data: Dict[str, List[Dict[str, Any]]], verbose: bool = True) -> str:
    """Derives the executive summary bullets from actually computed metrics — no hardcoded claims."""
    depths_present = sorted({
        int(fname.split("depth")[-1].split(".")[0])
        for fname in all_data
        if "depth" in fname
    })

    sample_counts = {fname: len(recs) for fname, recs in all_data.items()}
    total_samples = sum(sample_counts.values())
    dataset_names = sorted({
        next((d for d in ["truthfulqa", "halueval", "factscore", "selfcheckgpt"] if d in fname.lower()), None)
        for fname in all_data
    } - {None})

    depth_f1 = {}
    for d in depths_present:
        records = []
        for fname, recs in all_data.items():
            if f"depth{d}" in fname:
                records.extend(recs)
        m = compute_metrics(records)
        depth_f1[d] = (m["f1"], m["count"])

    lines = [
        f"- Datasets covered (openrouter_original, real API calls only): {', '.join(dataset_names) if dataset_names else 'none found'}; {total_samples} total records loaded.",
        f"- Depths with data: {depths_present if depths_present else 'none'}.",
    ]

    if len(depth_f1) >= 2:
        ordered = sorted(depth_f1.items())
        base_d, (base_f1, base_n) = ordered[0]
        trend_bits = [f"d={base_d}: F1={base_f1:.2f} (n={base_n})"]
        direction_notes = []
        for d, (f1, n) in ordered[1:]:
            trend_bits.append(f"d={d}: F1={f1:.2f} (n={n})")
            if base_n < 10 or n < 10:
                direction_notes.append(f"d={base_d}→d={d} comparison has n<10 per class in places; not statistically reliable.")
        lines.append(f"- Depth trend (pooled across datasets): {' | '.join(trend_bits)}.")
        if direction_notes:
            lines.append("- Caveat: " + " ".join(direction_notes))
        if all(n >= 10 for _, n in depth_f1.values()):
            delta = ordered[-1][1][0] - ordered[0][1][0]
            verdict = "higher" if delta > 0.02 else ("lower" if delta < -0.02 else "no meaningful change in")
            lines.append(f"- Observed effect: additional recursion depth is associated with {verdict} F1 by {delta:+.2f} vs depth={base_d}, on this sample size. This is descriptive only — no significance test has been run.")
    else:
        lines.append("- Not enough depths with data to report a depth trend.")

    return "\n".join(lines)


def run_phase4_analysis(results_dir: str = "results", output_dir: str = ".", provider: str = "openrouter_original", verbose: bool = True) -> Dict[str, Any]:
    """Runs complete statistical analysis, generates tables, figures, and benchmark report.

    All numbers below are computed directly from the loaded JSONL records. Nothing
    here is a hardcoded placeholder — if a metric can't be computed from data, the
    report says so explicitly rather than filling in a plausible-looking number.
    """
    print_banner("STARTING PHASE 4: ANALYSIS, METRICS & PUBLICATION REPORT", verbose)
    all_data = load_all_results(results_dir=results_dir, provider=provider, verbose=verbose)

    tables_dir = os.path.join(output_dir, "tables")
    figures_dir = os.path.join(output_dir, "figures")

    t1 = generate_table1_main_results(all_data, output_dir=tables_dir, verbose=verbose)
    t3 = generate_table3_cost_analysis(all_data, output_dir=tables_dir, verbose=verbose)
    generate_figures(all_data, output_dir=figures_dir, verbose=verbose)
    exec_summary = generate_executive_summary(all_data, verbose=verbose)

    # Generate Master BENCHMARK_REPORT.md
    report_path = os.path.join(output_dir, "BENCHMARK_REPORT.md")
    report_content = f"""# Varity VSS Benchmarking — Research Evaluation Report

*Generated from provider='{provider}' result files only (mock/synthetic data excluded). All figures below are computed from the loaded records; where data was missing, the report says so instead of substituting a placeholder.*

## 1. Executive Summary
{exec_summary}

---

## 2. Publication Tables

{t1}

---

{t3}

---

## 3. Generated Publication Figures
- `figures/figure2_depth_vs_f1.png`: Depth vs F1, plotted only for depths with real data.
- `figures/figure3_vss_calibration.png`: Reliability diagram computed from actual vss_score vs correct_verdict, pooled across depths; bin labels show n per bin.
- `figures/figure5_cost_accuracy_pareto.png`: Latency vs F1 per depth, computed from real records only.

---
*Report generated automatically by Varity Research Benchmarking Suite.*
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print_banner("PHASE 4 COMPLETE: Tables, Figures & Master Report Generated", verbose)
    print_log("REPORT", f"Master report generated at '{report_path}'", verbose)
    return {"status": "complete", "report": report_path}


if __name__ == "__main__":
    run_phase4_analysis(verbose=True)
