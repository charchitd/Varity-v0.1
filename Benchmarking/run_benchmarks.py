#!/usr/bin/env python
"""Varity VSS Benchmarking Master Pipeline Orchestrator.

Full lifecycle execution of research plan:
- Phase 1: Data Preparation & Normalization
- Phase 2: Experimental Matrix Execution
- Phase 3: Academic Baselines Execution
- Phase 4: Statistical Analysis, Tables & Publication Figures

Usage:
  python run_benchmarks.py --phase all --provider mock --limit 10
  python run_benchmarks.py --phase 2 --exp 1 --provider openai --limit 50
  python run_benchmarks.py --phase 4
"""

import argparse
import asyncio
import os
import sys
import time

# Ensure workspace root is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from Benchmarking.data_loader import run_phase1_data_prep
from Benchmarking.experiment_runner import run_experiment_suite
from Benchmarking.analyze_results import run_phase4_analysis


def print_master_banner():
    banner = r"""
================================================================================
  __      __           _ _         ____                  _                          _    
  \ \    / /          (_) |       |  _ \                | |                        | |   
   \ \  / /_ _ _ __ _ _| |_ _   _ | |_) | ___ _ __   ___| |__  _ __ ___   __ _ _ __| | __
    \ \/ / _` | '__| | | __| | | ||  _ < / _ \ '_ \ / __| '_ \| '_ ` _ \ / _` | '__| |/ /
     \  / (_| | |  | | | |_| |_| || |_) |  __/ | | | (__| | | | | | | | | (_| | |  |   < 
      \/ \__,_|_|  |_|_|\__|\__, ||____/ \___|_| |_|\___|_| |_|_| |_| |_|\__,_|_|  |_|\_\
                             __/ |                                                       
                            |___/    [Verdict Stability Scoring Benchmark Suite]
================================================================================
"""
    print(banner)


async def main_orchestrator():
    parser = argparse.ArgumentParser(description="Varity VSS Benchmark Master Orchestrator")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "1", "2", "3", "4", "prep", "exp", "baselines", "analysis"],
        help="Pipeline phase to execute (1: Data Prep, 2/3: Experiments & Baselines, 4: Analysis & Figures, or 'all')",
    )
    parser.add_argument(
        "--exp",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5, 6],
        help="Experiment ID for Phase 2/3 (1: Main Results, 2: Depth Ablation, 3: Cross-Model, 4: Cost, 5: Calibration, 6: Error Analysis)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["truthfulqa", "selfcheckgpt", "factscore", "halueval"],
        help="Datasets to include in benchmark run",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="mock",
        help="LLM Provider: 'mock' (offline dry-run simulation), 'openai', 'anthropic', 'gemini'",
    )
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=[0, 1, 2],
        help="Recursion depths to evaluate (e.g. 0 1 2 3)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max number of samples to process per dataset (set to 0 or omit for full dataset)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Direct API key override (otherwise uses OPENAI_API_KEY / VARITY_API_KEY env vars)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=True,
        help="Enable ultra-verbose step-by-step progress logging",
    )
    args = parser.parse_args()

    print_master_banner()
    t_start = time.time()
    limit_val = None if args.limit <= 0 else args.limit

    print(f"[ORCHESTRATOR] Starting benchmark execution with configuration:")
    print(f"  • Selected Phase:   {args.phase.upper()}")
    print(f"  • Provider:         {args.provider.upper()} {'(Offline Simulation Mode)' if args.provider == 'mock' else '(Live Model API)'}")
    print(f"  • Datasets:         {', '.join(args.datasets)}")
    print(f"  • Evaluation Depths:{args.depths}")
    print(f"  • Samples / Dataset:{limit_val or 'All available'}")
    print(f"  • Verbosity Mode:   {'ENABLED (verbose=True)' if args.verbose else 'QUIET'}\n")

    # Phase 1: Data Preparation
    if args.phase in ("all", "1", "prep"):
        print("[PHASE 1] Launching Data Preparation & Standard Schema Normalization...")
        run_phase1_data_prep(
            datasets_to_load=args.datasets,
            limit=limit_val,
            output_dir="data",
            verbose=args.verbose
        )

    # Phase 2 & 3: Experiments & Baselines
    if args.phase in ("all", "2", "3", "exp", "baselines"):
        print(f"\n[PHASE 2 & 3] Launching Experiment Suite (Experiment ID {args.exp})...")
        await run_experiment_suite(
            experiment_id=args.exp,
            datasets=args.datasets,
            provider_name=args.provider,
            depths=args.depths,
            limit=limit_val,
            run_baselines=True,
            output_dir="results",
            api_key=args.api_key,
            verbose=args.verbose
        )

    # Phase 4: Analysis & Figures
    if args.phase in ("all", "4", "analysis"):
        print("\n[PHASE 4] Launching Statistical Analysis, Tables & Publication Figures Generation...")
        run_phase4_analysis(
            results_dir="results",
            output_dir=".",
            verbose=args.verbose
        )

    total_time = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"  ALL BENCHMARKING OPERATIONS COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print(f"  • Data directory:    'Benchmarking/data/'")
    print(f"  • Results directory: 'Benchmarking/results/'")
    print(f"  • Tables directory:  'Benchmarking/tables/'")
    print(f"  • Figures directory: 'Benchmarking/figures/'")
    print(f"  • Master Report:     'Benchmarking/BENCHMARK_REPORT.md'")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    asyncio.run(main_orchestrator())
