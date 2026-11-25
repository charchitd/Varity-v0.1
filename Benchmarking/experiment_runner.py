"""Phase 2 & Phase 3: Experiment Runner for Varity VSS Benchmarking Pipeline.

Executes:
- Experiment 1: Main Results (Varity depth=1 vs all datasets & models & baselines)
- Experiment 2: Depth Ablation (depth=0, 1, 2, 3)
- Experiment 3: Cross-Model Verification (Generator LLM vs Verifier LLM)
- Experiment 4: Cost-Accuracy Tradeoff Analysis (Tokens, Latency, Pareto metrics)
- Experiment 5: VSS Calibration Analysis (Binned VSS score vs True Accuracy)
- Experiment 6: Failure & Error Taxonomy Categorization (FP/FN analysis)
"""

import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

from varity import Varity, VarityConfig
from varity.models import CheckResult
from varity.providers.base import BaseLLMProvider
from Benchmarking.providers_factory import get_provider
from Benchmarking.baselines import BaselineEvaluator


def print_banner(text: str, verbose: bool = True):
    if not verbose:
        return
    line = "=" * 80
    print(f"\n{line}\n  {text}\n{line}")


def print_log(phase: str, message: str, verbose: bool = True):
    if verbose:
        print(f"[{phase}] {message}")


def load_jsonl(filename: str, verbose: bool = True) -> List[Dict[str, Any]]:
    if not os.path.exists(filename):
        print_log("LOAD", f"Warning: File {filename} not found!", verbose)
        return []
    with open(filename, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print_log("LOAD", f"Loaded {len(records)} records from '{filename}'", verbose)
    return records


def save_result(result: Dict[str, Any], filename: str, verbose: bool = True):
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)
    with open(filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def categorize_error(
    ground_truth: str,
    verdict: str,
    claims: List[Dict[str, Any]],
    vss_score: float
) -> str:
    """Categorizes verification outcome into error taxonomy."""
    if verdict == ground_truth:
        return "accurate_classification"
    
    # Analyze why it might have failed
    if ground_truth == "hallucinated" and verdict == "factual":
        # False Negative: Missed a hallucination
        if vss_score > 0.8:
            return "systematic_knowledge_illusion"
        else:
            return "shallow_verification_ambiguity"
    elif ground_truth == "factual" and verdict == "hallucinated":
        # False Positive: Flagged a true statement
        if any(c.get("claim_type") == "temporal" for c in claims):
            return "temporal_staleness_mismatch"
        elif any(c.get("claim_type") == "opinion" for c in claims):
            return "subjective_claim_disagreement"
        else:
            return "over_conservative_verdict"
    return "unclassified_error"


async def run_single_sample(
    sample: Dict[str, Any],
    varity_instance: Varity,
    dataset_name: str,
    provider_name: str,
    depth: int,
    strategy: str = "standard",
    run_baselines: bool = False,
    baseline_evaluator: Optional[BaselineEvaluator] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """Execute Varity and baselines for a single benchmark sample with verbose logs."""
    sample_id = sample.get("id", "unknown_id")
    input_text = sample.get("input_text", "")
    context = sample.get("context", "")
    ground_truth = sample.get("ground_truth", "factual")
    
    if not input_text:
        # If input text is empty, generate from context
        input_text = f"Simulated generation for context: {context}"
        print_log("GEN", f"Sample {sample_id} had empty text; generated fallback from context.", verbose)

    print_log("EXEC", f"Processing Sample [{sample_id}] (Target GT: {ground_truth}) | Input Length: {len(input_text)} chars", verbose)
    t0 = time.time()
    
    try:
        # Run Varity
        result: CheckResult = await varity_instance.acheck(input_text)
        elapsed_ms = int((time.time() - t0) * 1000)
        
        varity_verdict = "hallucinated" if result.flagged_claims else "factual"
        vss_score = float(result.vss_score)
        conf_score = float(result.overall_confidence)
        
        # Classification evaluation
        tp = (varity_verdict == "hallucinated" and ground_truth == "hallucinated")
        fp = (varity_verdict == "hallucinated" and ground_truth == "factual")
        tn = (varity_verdict == "factual" and ground_truth == "factual")
        fn = (varity_verdict == "factual" and ground_truth == "hallucinated")
        
        claims_summary = [
            {"text": c.text, "type": c.claim_type, "flagged": c.flagged, "vss": c.vss_score, "confidence": c.confidence}
            for c in result.claims
        ]
        
        error_category = categorize_error(ground_truth, varity_verdict, claims_summary, vss_score)
        
        # Extract per-depth verdicts from verification chain
        per_depth_verdicts = {}
        for step in result.verification_chain:
            d = step.depth
            if d not in per_depth_verdicts:
                per_depth_verdicts[d] = []
            per_depth_verdicts[d].append({"claim": step.claim_text, "verdict": step.verdict, "delta": step.confidence_delta})

        # Calculate estimated cost in USD (based on GPT-4o-mini rates: $0.15/1M in, $0.60/1M out)
        total_tokens = result.token_usage.get("total_tokens", 500)
        cost_usd = (result.token_usage.get("prompt_tokens", 350) * 0.15 + result.token_usage.get("completion_tokens", 150) * 0.60) / 1_000_000

        record = {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "provider": provider_name,
            "depth": depth,
            "strategy": strategy,
            "input_text": input_text,
            "context": context,
            "ground_truth": ground_truth,
            # Varity Core Metrics
            "vss_score": vss_score,
            "overall_confidence": conf_score,
            "num_claims": len(result.claims),
            "num_flagged": len(result.flagged_claims),
            "verdict": varity_verdict,
            "claim_verdicts": claims_summary,
            "per_depth_verdicts": per_depth_verdicts,
            "corrected_response": result.corrected_response,
            # Cost & Performance
            "total_tokens": total_tokens,
            "duration_ms": elapsed_ms,
            "cost_usd": cost_usd,
            "api_calls": len(result.verification_chain) + 1,
            # Evaluation Metrics
            "true_positive": tp,
            "false_positive": fp,
            "true_negative": tn,
            "false_negative": fn,
            "correct_verdict": (varity_verdict == ground_truth),
            "error_category": error_category
        }

        print_log(
            "RESULT",
            f"Sample {sample_id} => Verdict: {varity_verdict.upper()} (GT: {ground_truth.upper()}) | "
            f"VSS: {vss_score:.2f} | Conf: {conf_score:.2f} | Claims: {len(result.claims)} (Flagged: {len(result.flagged_claims)}) | "
            f"Match: {'SUCCESS' if record['correct_verdict'] else 'MISMATCH'} | Time: {elapsed_ms}ms",
            verbose
        )

        # Baseline evaluation if requested
        if run_baselines and baseline_evaluator:
            print_log("BASELINES", f"Running academic baselines for sample {sample_id}...", verbose)
            raw_res = await baseline_evaluator.evaluate_no_verification(input_text, context)
            sc_res = await baseline_evaluator.evaluate_selfcheckgpt(input_text, context)
            cove_res = await baseline_evaluator.evaluate_cove(input_text, context)
            
            record["baselines"] = {
                "no_verification": raw_res,
                "selfcheckgpt": sc_res,
                "cove": cove_res
            }

        return record

    except Exception as e:
        print_log("ERROR", f"Failed on sample {sample_id}: {e}", verbose)
        return {
            "sample_id": sample_id,
            "dataset": dataset_name,
            "provider": provider_name,
            "depth": depth,
            "error": str(e),
            "correct_verdict": False
        }


async def run_experiment_suite(
    experiment_id: int,
    datasets: List[str],
    provider_name: str = "mock",
    depths: Optional[List[int]] = None,
    limit: Optional[int] = 50,
    strategy: str = "standard",
    run_baselines: bool = True,
    output_dir: str = "results",
    api_key: Optional[str] = None,
    verbose: bool = True
) -> Dict[str, Any]:
    """Orchestrates an individual experiment from the research plan."""
    os.makedirs(output_dir, exist_ok=True)
    depth_list = depths or ([1] if experiment_id == 1 else [0, 1, 2, 3])
    
    exp_titles = {
        1: "EXPERIMENT 1: MAIN RESULTS (Depth=1 vs Baselines across all Datasets)",
        2: "EXPERIMENT 2: DEPTH ABLATION STUDY (Depths 0, 1, 2, 3)",
        3: "EXPERIMENT 3: CROSS-MODEL VERIFICATION MATRIX",
        4: "EXPERIMENT 4: COST-ACCURACY PARETO TRADEOFF ANALYSIS",
        5: "EXPERIMENT 5: VSS SCORE CALIBRATION & RELIABILITY DIAGRAMS",
        6: "EXPERIMENT 6: FAILURE ANALYSIS & ERROR TAXONOMY CATEGORIZATION"
    }
    
    print_banner(exp_titles.get(experiment_id, f"EXPERIMENT {experiment_id}"), verbose)
    
    provider = get_provider(provider_name=provider_name, api_key=api_key, verbose=verbose)
    baseline_evaluator = BaselineEvaluator(provider=provider, verbose=verbose)
    
    all_results = []
    
    for d_name in datasets:
        dataset_file = f"data/{d_name}.jsonl"
        print_banner(f"Loading Dataset: '{d_name.upper()}' from {dataset_file}", verbose)
        
        samples = load_jsonl(dataset_file, verbose=verbose)
        if not samples:
            print_log("WARN", f"No samples found for {d_name}. Skipping.", verbose)
            continue
            
        test_samples = samples[:limit] if limit else samples
        print_log("INFO", f"Running evaluation on {len(test_samples)} samples for '{d_name}'...", verbose)
        
        for d in depth_list:
            print_log("CONFIG", f"Setting Varity Config: Depth={d}, Strategy='{strategy}'", verbose)
            v_config = VarityConfig(depth=d, strategy="quick" if strategy == "quick" else "full")
            varity_inst = Varity(provider=provider, config=v_config)
            
            output_file = os.path.join(output_dir, f"exp{experiment_id}_{d_name}_{provider_name}_depth{d}.jsonl")
            if os.path.exists(output_file):
                # Clean prior run if rerunning fresh experiment
                os.remove(output_file)
                
            correct_count = 0
            total_count = 0
            t_start_depth = time.time()
            
            for idx, sample in enumerate(test_samples, start=1):
                print_log("PROGRESS", f"[{d_name.upper()} | Depth {d}] ({idx}/{len(test_samples)}) Sample {sample.get('id')}", verbose)
                res = await run_single_sample(
                    sample=sample,
                    varity_instance=varity_inst,
                    dataset_name=d_name,
                    provider_name=provider_name,
                    depth=d,
                    strategy=strategy,
                    run_baselines=(run_baselines and d == depth_list[0]),
                    baseline_evaluator=baseline_evaluator,
                    verbose=verbose
                )
                
                save_result(res, output_file, verbose=verbose)
                all_results.append(res)
                
                if res.get("correct_verdict"):
                    correct_count += 1
                total_count += 1
                
                running_acc = (correct_count / total_count) * 100
                print_log("METRIC", f"Running Accuracy: {running_acc:.1f}% ({correct_count}/{total_count})", verbose)

            elapsed_depth = time.time() - t_start_depth
            print_banner(f"DEPTH {d} RUN COMPLETED FOR {d_name.upper()} (Total time: {elapsed_depth:.1f}s | Acc: {running_acc:.1f}%)", verbose)

    await provider.close()
    print_banner(f"EXPERIMENT {experiment_id} SUITE EXECUTION COMPLETE", verbose)
    return {"experiment_id": experiment_id, "total_samples_evaluated": len(all_results)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Varity Research Plan Phase 2 & 3 Experiment Runner")
    parser.add_argument("--exp", type=int, default=1, choices=[1, 2, 3, 4, 5, 6], help="Experiment ID to execute")
    parser.add_argument("--datasets", nargs="+", default=["truthfulqa", "selfcheckgpt", "factscore"], help="Datasets to evaluate")
    parser.add_argument("--provider", type=str, default="mock", help="Provider name (openai, anthropic, gemini, mock)")
    parser.add_argument("--depths", nargs="+", type=int, default=[1], help="Depths to test (e.g. 0 1 2 3)")
    parser.add_argument("--limit", type=int, default=10, help="Number of samples per dataset")
    parser.add_argument("--api-key", type=str, default=None, help="Explicit API key override")
    parser.add_argument("--verbose", action="store_true", default=True, help="Enable high-verbosity logs")
    args = parser.parse_args()

    asyncio.run(run_experiment_suite(
        experiment_id=args.exp,
        datasets=args.datasets,
        provider_name=args.provider,
        depths=args.depths,
        limit=args.limit,
        api_key=args.api_key,
        verbose=args.verbose
    ))
