# Varity VSS Benchmarking Pipeline — Complete Guide

This repository contains the complete end-to-end benchmarking infrastructure for the **Verdict Stability Score (VSS)** research paper across **Phases 1 through 5**.

---

## 🚀 Quick Start

### 1. Dry Run / Full Offline Simulation Mode (No API keys needed)
You can run the entire 4-phase benchmarking suite immediately in simulation mode to inspect all verbose output logs:
```bash
python run_benchmarks.py --phase all --provider mock --limit 10
```

### 2. Live Evaluation with Real LLMs (When you supply API keys)
Simply set your API key environment variable or pass it via `--api-key`:

```bash
# Option A: Export environment variable
export OPENAI_API_KEY="sk-..."       # For OpenAI (GPT-4o, GPT-4o-mini)
export ANTHROPIC_API_KEY="sk-ant-..." # For Claude (Claude 3.5 Sonnet)
export GEMINI_API_KEY="..."           # For Google Gemini (Gemini 1.5 Flash/Pro)
export OPENROUTER_API_KEY="sk-or-..." # (Or OpenRouter for single-key multi-model access)

# Option B: Pass via CLI
python run_benchmarks.py --phase all --provider openai --limit 50 --api-key "sk-..."
```

---

## 📊 Phase-by-Phase Breakdown

| Phase | Script | Description | Output Files |
|---|---|---|---|
| **Phase 1: Data Prep** | [`data_loader.py`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/data_loader.py) | Downloads & normalizes TruthfulQA, HaluEval, SelfCheckGPT WikiBio, & FActScore into a unified JSONL schema. | `data/*.jsonl` |
| **Phase 2 & 3: Experiments & Baselines** | [`experiment_runner.py`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/experiment_runner.py) | Executes Varity across depths (0, 1, 2, 3) alongside academic baselines (No verification, SelfCheckGPT, CoVe). | `results/*.jsonl` |
| **Phase 4: Analysis & Figures** | [`analyze_results.py`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/analyze_results.py) | Computes Precision, Recall, F1, AUROC, ECE; synthesizes LaTeX/Markdown Tables 1-6 & publication-ready Figures 1-5. | `tables/*.md`, `figures/*.png`, `BENCHMARK_REPORT.md` |
| **Master Orchestrator** | [`run_benchmarks.py`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/run_benchmarks.py) | Single master CLI orchestrating all phases with high-verbosity logging (`verbose=True`). | Full pipeline execution |

---

## 🧪 Running Specific Experiments

### Experiment 1: Main Results (Table 1)
Evaluates Varity at depth=1 against all 4 datasets and baselines:
```bash
python run_benchmarks.py --phase 2 --exp 1 --provider openai --limit 100
```

### Experiment 2: Depth Ablation Study (Figure 2)
Tests recursion depths $d \in \{0, 1, 2, 3\}$ to prove the value of recursive self-consistency:
```bash
python run_benchmarks.py --phase 2 --exp 2 --depths 0 1 2 3 --provider openai --limit 50
```

### Experiment 3: Cross-Model Verification (Table 2)
Generates with one model and verifies with another:
```bash
python run_benchmarks.py --phase 2 --exp 3 --provider anthropic --limit 50
```

### Experiment 4: Analysis & Figure Generation
Regenerates all summary tables, charts, and report from existing results:
```bash
python run_benchmarks.py --phase 4
```

---

## 📈 Key Output Artifacts
- **Tables**: [`tables/table1_main_results.md`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/tables/table1_main_results.md), [`tables/table3_cost_tradeoff.md`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/tables/table3_cost_tradeoff.md)
- **Figures**: [`figures/figure2_depth_vs_f1.png`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/figures/figure2_depth_vs_f1.png), [`figures/figure3_vss_calibration.png`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/figures/figure3_vss_calibration.png), [`figures/figure5_cost_accuracy_pareto.png`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/figures/figure5_cost_accuracy_pareto.png)
- **Executive Summary**: [`BENCHMARK_REPORT.md`](file:///d:/job/Research%20Aston/GenAI%20Relaibility/Varity%20v0.1/Benchmarking/BENCHMARK_REPORT.md)
