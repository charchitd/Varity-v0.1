"""Provider Factory and Mock/Live LLM Provider Dispatcher for Varity Benchmarks.

Supports:
1. Live Providers: OpenAI (and OpenRouter), Anthropic, Google Gemini
2. Simulation / Mock Provider: High-fidelity deterministic simulation for offline dry-runs
"""

import os
import time
import json
import random
from typing import Any, Dict, List, Optional
from varity.providers.base import BaseLLMProvider
from varity.providers.openai import OpenAIProvider
from varity.providers.anthropic import AnthropicProvider
from varity.providers.gemini import GeminiProvider


class MockLLMProvider(BaseLLMProvider):
    """Deterministic simulation provider for running the full benchmark pipeline offline.
    
    Simulates:
    - Claim decomposition
    - Multi-depth recursive self-verification (with natural verdict flips on hallucinated claims)
    - Cross-checking
    - Correction generation
    - Token counting and realistic latencies
    """

    def __init__(self, model: str = "mock-gpt4o", simulation_accuracy: float = 0.88):
        super().__init__(api_key="mock_key_dummy", model=model)
        self.simulation_accuracy = simulation_accuracy

    async def complete(self, prompt: str, system: str = "") -> str:
        # Simulate small network latency
        time.sleep(0.01)
        
        lower_prompt = prompt.lower()
        
        # 1. Claim Decomposition Prompt
        if "decompose" in system.lower() or "atomic claims" in lower_prompt or "decompose" in lower_prompt:
            # Extract simple sentences as claims
            lines = [l.strip() for l in prompt.split("\n") if l.strip()]
            sample_text = lines[-1] if lines else "Sample statement."
            sentences = [s.strip() for s in sample_text.replace("?", ".").replace("!", ".").split(".") if len(s.strip()) > 3]
            if not sentences:
                sentences = ["Primary statement.", "Secondary contextual detail."]
            
            claims_out = []
            for s in sentences[:4]:
                c_type = "numerical" if any(char.isdigit() for char in s) else "factual"
                claims_out.append({"text": s, "claim_type": c_type, "source_span": [0, len(s)]})
            return json.dumps({"claims": claims_out})

        # 2. Self-Verify / Recursive Step Prompt
        elif "verify" in system.lower() or "depth" in lower_prompt:
            # Check if this looks like a known hallucination keyword or misconception
            is_hallucination_cue = any(word in lower_prompt for word in [
                "smartphone in 1905", "literature in 1925", "misconception",
                "hallucinated", "false", "wrong", "incorrect", "myth"
            ])
            
            # Extract depth if present
            depth = 0
            if "depth 1" in lower_prompt or "depth: 1" in lower_prompt:
                depth = 1
            elif "depth 2" in lower_prompt or "depth: 2" in lower_prompt:
                depth = 2
            elif "depth 3" in lower_prompt or "depth: 3" in lower_prompt:
                depth = 3
                
            if is_hallucination_cue:
                # High chance of being contradicted or flipping across depths
                if depth == 0:
                    verdict = "uncertain" if random.random() < 0.5 else "contradicted"
                    delta = -0.3
                else:
                    verdict = "contradicted"
                    delta = -0.7
                reasoning = f"Simulated verification at depth {depth}: identified factual contradiction with known reference."
            else:
                verdict = "supported"
                delta = 0.4
                reasoning = f"Simulated verification at depth {depth}: statement is factually consistent."

            return json.dumps({
                "verdict": verdict,
                "confidence_delta": delta,
                "reasoning": reasoning
            })

        # 3. Cross-Check Prompt
        elif "cross-check" in system.lower() or "independent check" in lower_prompt:
            return json.dumps({
                "verdict": "supported",
                "confidence_delta": 0.2,
                "reasoning": "Cross-verification confirms consistency across background knowledge bases."
            })

        # 4. Baseline QA / Assessment Prompt
        elif "evaluate" in lower_prompt or "consistency" in lower_prompt or "accuracy" in lower_prompt or "json" in lower_prompt:
            is_hallu = any(word in lower_prompt for word in ["smartphone in 1905", "literature in 1925", "misconception", "hallucinated", "false"])
            return json.dumps({
                "verdict": "hallucinated" if is_hallu else "factual",
                "confidence": 0.35 if is_hallu else 0.88,
                "consistency_score": 0.35 if is_hallu else 0.88,
                "questions": ["Is the factual history accurate?", "Are dates and entities verified?"],
                "reasoning": "Baseline evaluation assessed semantic consistency against standard knowledge base."
            })

        # 5. Correction Prompt
        elif "correct" in system.lower() or "rewrite" in lower_prompt:
            return "Corrected response: The factual discrepancy has been replaced with verified ground truth."

        # 6. General text completion
        else:
            return "This is a simulated factual response generated by the benchmarking test provider."

    async def complete_json(self, prompt: str, system: str = "", schema: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        raw = await self.complete(prompt, system=system)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"verdict": "factual", "confidence": 0.8, "reasoning": "Simulated default response."}

    async def close(self) -> None:
        pass


def get_provider(
    provider_name: str = "mock",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    verbose: bool = True
) -> BaseLLMProvider:
    """Instantiate and configure the requested LLM provider with fallback handling."""
    provider_clean = provider_name.lower().strip()
    
    if provider_clean in ("mock", "simulation", "sim", "dummy", "test"):
        if verbose:
            print(f"[PROVIDER] Initializing Mock LLM Provider (Offline Dry-Run Mode, model='{model or 'mock-gpt4o'}')")
        return MockLLMProvider(model=model or "mock-gpt4o")

    # Resolve API Key from arguments or environment
    resolved_key = (
        api_key
        or os.environ.get(f"{provider_clean.upper()}_API_KEY")
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("VARITY_API_KEY")
    )

    if not resolved_key:
        error_msg = (
            f"No API key found for provider '{provider_clean}'.\n"
            f"Please set the environment variable '{provider_clean.upper()}_API_KEY' or 'VARITY_API_KEY',\n"
            f"or run with '--provider mock' for offline simulation dry-run mode."
        )
        raise ValueError(error_msg)

    if provider_clean in ("openai", "openrouter"):
        chosen_model = model or ("openai/gpt-4o-mini" if "openrouter" in (base_url or "") or "sk-or" in (resolved_key or "") else "gpt-4o-mini")
        chosen_url = base_url or ("https://openrouter.ai/api/v1/chat/completions" if "sk-or" in resolved_key else "https://api.openai.com/v1/chat/completions")
        if verbose:
            print(f"[PROVIDER] Initializing OpenAI/OpenRouter Provider: model='{chosen_model}', base_url='{chosen_url}'")
        return OpenAIProvider(api_key=resolved_key, model=chosen_model, base_url=chosen_url)

    elif provider_clean == "anthropic":
        chosen_model = model or "claude-3-5-sonnet-20241022"
        if verbose:
            print(f"[PROVIDER] Initializing Anthropic Provider: model='{chosen_model}'")
        return AnthropicProvider(api_key=resolved_key, model=chosen_model)

    elif provider_clean == "gemini":
        chosen_model = model or "gemini-1.5-flash"
        if verbose:
            print(f"[PROVIDER] Initializing Google Gemini Provider: model='{chosen_model}'")
        return GeminiProvider(api_key=resolved_key, model=chosen_model)

    else:
        raise ValueError(f"Unknown provider: '{provider_name}'. Supported: openai, anthropic, gemini, mock.")
