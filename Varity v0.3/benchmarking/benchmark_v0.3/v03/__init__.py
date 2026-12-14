"""Varity v0.3: prefix-length and strict-flag aggregation study. Reuses the frozen v0.2 package unchanged."""

import sys
from pathlib import Path

V02_ROOT = Path(__file__).resolve().parents[2] / "benchmark_v0.2"
if str(V02_ROOT) not in sys.path:
    sys.path.append(str(V02_ROOT))

from v02.client import MODELS, ModelSpec  # noqa: E402

GPT, QWEN = "openai/gpt-4o-mini", "qwen/qwen3.6-35b-a3b"
LLAMA = "meta-llama/llama-3.3-70b-instruct"
MODELS.setdefault(LLAMA, ModelSpec(LLAMA, "llama33", 0.22, 0.50,
                                   {"provider": {"order": ["Parasail"], "allow_fallbacks": False}}))
ALL_MODELS = [GPT, QWEN, LLAMA]
SEED = 20261118
