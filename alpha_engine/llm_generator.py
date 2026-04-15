from __future__ import annotations

import json
import logging
import re
from typing import Iterable

import requests

from alpha_engine.parser import AlphaParser
from alpha_engine.utils import EngineConfig


LOGGER = logging.getLogger(__name__)
LINE_PREFIX_RE = re.compile(r"^(\d+[\).\s-]+|[-*]\s+)")


class OllamaAlphaGenerator:
    def __init__(self, config: EngineConfig, parser: AlphaParser) -> None:
        self.config = config
        self.parser = parser

    def generate(self, count: int | None = None) -> list[str]:
        target_count = self.config.llm_seed_count if count is None else count
        if target_count <= 0:
            return []
        prompt = self._build_prompt(target_count)
        try:
            response = requests.post(
                self.config.ollama_url,
                json={
                    "model": self.config.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.90,
                        "top_p": 0.90,
                        "num_predict": 320,
                    },
                },
                timeout=self.config.request_timeout,
            )
            response.raise_for_status()
            payload = response.json()
            raw_text = payload.get("response", "")
            alphas = self._extract_valid_alphas(raw_text)
            if len(alphas) >= max(3, target_count // 2):
                LOGGER.info("Generated %s alpha seeds from Ollama.", len(alphas))
                return alphas[:target_count]
            LOGGER.warning("Ollama returned too few valid alphas; falling back to formulaic templates.")
        except requests.RequestException as exc:
            LOGGER.warning("Failed to reach Ollama at %s: %s", self.config.ollama_url, exc)
        except (ValueError, json.JSONDecodeError) as exc:
            LOGGER.warning("Failed to decode Ollama response: %s", exc)

        return self._fallback_alphas(target_count)

    def _build_prompt(self, count: int) -> str:
        return f"""
You are generating WorldQuant-style formulaic alpha expressions inspired by the 101 Formulaic Alphas dataset.

Return exactly {count} candidate expressions.
One expression per line.
Do not number them.
Do not explain anything.
Do not use markdown.

Allowed primitives only:
- close, open, high, low, vwap
- volume, adv20
- returns

Allowed operators only:
- rank(x)
- sign(x)
- ts_rank(x, n)
- ts_mean(x, n)
- ts_min(x, n)
- ts_max(x, n)
- delta(x, n)
- ts_delay(x, n)
- correlation(x, y, n)
- covariance(x, y, n)
- stddev(x, n)

Allowed comparisons and conditional logic:
- (condition ? expr1 : expr2)
- Example condition: volume > adv20

Use only lookbacks: 5, 10, 20, 60.
Prefer longer lookbacks like 20 and 60 when possible.
Avoid ultra-short, high-churn signals unless they are clearly necessary.

Style rules:
- Wrap every final expression as rank(expression)
- Use structured templates only:
  1. momentum: rank(ts_rank(close - ts_delay(close, n), m))
  2. mean reversion: rank(-(close - ts_mean(close, n)))
  3. volume: rank((volume / ts_mean(volume, n)) * returns)
  4. volatility: rank(stddev(returns, n))
  5. hybrid: rank((close - vwap) * (volume / adv20))
- Keep operator nesting shallow, with at most 2-3 nested operators.
- Avoid invalid combinations, repeated ts_mean chains, and nested divisions.

Good examples:
rank(ts_rank((close - ts_delay(close, 20)), 60))
rank(-(close - ts_mean(close, 20)))
rank(((volume / ts_mean(volume, 20)) * returns))
rank(stddev(returns, 60))
rank(((close - vwap) * (volume / adv20)))
""".strip()

    def _extract_valid_alphas(self, raw_text: str) -> list[str]:
        candidates: list[str] = []
        seen: set[str] = set()
        for raw_line in raw_text.splitlines():
            cleaned = LINE_PREFIX_RE.sub("", raw_line.strip())
            cleaned = cleaned.strip("`\"' ,")
            if not cleaned:
                continue
            fragments = [cleaned]
            for fragment in fragments:
                if fragment in seen:
                    continue
                if self.parser.is_valid(fragment):
                    normalized = self.parser.to_brain_expression(fragment)
                    if normalized not in seen:
                        seen.add(normalized)
                        candidates.append(normalized)
        return candidates

    def _fallback_alphas(self, count: int) -> list[str]:
        seeds = [
            "rank(ts_rank((close - ts_delay(close, 20)), 60))",
            "rank(ts_rank((close - ts_delay(close, 10)), 20))",
            "rank(-(close - ts_mean(close, 20)))",
            "rank(-(close - ts_mean(close, 60)))",
            "rank(((volume / ts_mean(volume, 20)) * returns))",
            "rank(((volume / ts_mean(volume, 60)) * returns))",
            "rank(stddev(returns, 20))",
            "rank(stddev(returns, 60))",
            "rank(((close - vwap) * (volume / adv20)))",
        ]
        valid = [self.parser.to_brain_expression(alpha) for alpha in seeds if self.parser.is_valid(alpha)]
        return valid[:count]


def merge_unique(expressions: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for expression in expressions:
        if expression not in seen:
            seen.add(expression)
            unique.append(expression)
    return unique
