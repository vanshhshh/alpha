from __future__ import annotations

"""Configuration and shared helpers for Groq-backed LLM integrations."""

import os

from alpha_engine.env_loader import load_local_env

load_local_env()

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.1-8b-instant"

REFLECTION_INTERVAL_MINUTES = 10
HYPOTHESIS_CACHE_MINUTES = 30
HYPOTHESIS_MIX_RATIO = 0.30

ML_UNCERTAIN_LOW = 0.35
ML_UNCERTAIN_HIGH = 0.65
LLM_SCORER_THRESHOLD = 18

RL_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
RL_REWARD_WEIGHTS = {"sharpe": 0.4, "fitness": 0.4, "turnover": 0.2}

FAST_EXPRESSION_REFERENCE = """
Operators available: rank(), ts_mean(), ts_std(), ts_max(), ts_min(), ts_delta(), ts_rank(), ts_corr(),
ts_zscore(), log(), abs(), sign(), power(), divide(), add(), subtract(), multiply(), sigmoid(), tanh()
Fields available: close, open, high, low, volume, vwap, returns, adv20, adv60, cap, shares
Constraints:
- Expressions must be valid Python-like nested function calls
- No loops, no conditionals, no variable assignments
- Output must be a single scalar expression per stock per day
- Typical good alpha: rank(ts_corr(returns, volume, 10)) * -1
- Avoid: division by zero, extremely nested expressions (>5 levels), using raw prices without normalization
""".strip()

ENGINE_COMPATIBILITY_NOTE = """
Local engine compatibility note:
- The current parser is stricter than the broad reference above.
- Prefer this safe subset when generating expressions: rank, ts_rank, ts_mean, ts_min, ts_max, delta/ts_delta,
  ts_delay/delay, correlation/ts_corr, covariance, stddev/ts_std, sign, close, open, high, low, vwap, volume,
  returns, adv20.
- Return compact expressions that can be normalized into a single valid local alpha expression.
""".strip()


def groq_enabled() -> bool:
    """Return True when a Groq API key is available in the environment."""

    return bool(GROQ_API_KEY)


def build_openai_client():
    """Create an OpenAI-compatible client configured for Groq."""

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is not installed.") from exc
    return OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_BASE_URL)
