from __future__ import annotations

"""Semantic LLM scoring for uncertain alpha candidates."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from alpha_engine.llm_config import (
    GROQ_MODEL,
    LLM_SCORER_THRESHOLD,
    ML_UNCERTAIN_HIGH,
    ML_UNCERTAIN_LOW,
    build_openai_client,
    groq_enabled,
)

LOGGER = logging.getLogger(__name__)


class LLMScorer:
    """Score structurally uncertain candidates before expensive full evaluation."""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir).resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.artifact_dir / "llm_scorer.jsonl"
        self._cooldown_until = 0.0

    def score_candidates(self, candidates: list[str], ml_scores: Sequence[float | None]) -> list[str]:
        """Filter uncertain candidates using the LLM and keep others by default."""

        if not candidates:
            return []
        if self._cooldown_until > datetime.now(timezone.utc).timestamp():
            return self._dedupe_preserve_order(candidates)

        aligned_scores = list(ml_scores)
        if len(aligned_scores) < len(candidates):
            aligned_scores.extend([None] * (len(candidates) - len(aligned_scores)))

        default_kept: list[str] = []
        uncertain: list[tuple[str, float]] = []
        for expression, ml_score in zip(candidates, aligned_scores, strict=False):
            if ml_score is None or ml_score < ML_UNCERTAIN_LOW or ml_score > ML_UNCERTAIN_HIGH:
                default_kept.append(expression)
                continue
            uncertain.append((expression, float(ml_score)))

        if not uncertain or not groq_enabled():
            return self._dedupe_preserve_order(default_kept + [expression for expression, _ in uncertain])

        kept_uncertain: list[str] = []
        failed_patterns = self._load_failed_patterns()

        try:
            client = build_openai_client()
        except Exception as exc:
            LOGGER.warning("LLM scorer unavailable: %s", exc)
            self._cooldown_until = datetime.now(timezone.utc).timestamp() + 300
            return self._dedupe_preserve_order(default_kept + [expression for expression, _ in uncertain])

        for batch_start in range(0, len(uncertain), 20):
            batch = uncertain[batch_start : batch_start + 20]
            decisions = self._score_batch(client, batch=batch, failed_patterns=failed_patterns)
            decision_map = {item["expression"]: item for item in decisions}
            batch_kept: list[str] = []
            for expression, _ in batch:
                item = decision_map.get(expression)
                if item is None:
                    kept_uncertain.append(expression)
                    batch_kept.append(expression)
                    continue
                composite = int(item["rationale_score"]) + int(item["novelty_score"]) + int(item["regime_score"])
                if bool(item["keep"]) or composite >= LLM_SCORER_THRESHOLD:
                    kept_uncertain.append(expression)
                    batch_kept.append(expression)
            self._append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "batch_size": len(batch),
                    "kept_count": len(batch_kept),
                    "decisions": decisions,
                }
            )

        return self._dedupe_preserve_order(default_kept + kept_uncertain)

    def _score_batch(self, client, batch: list[tuple[str, float]], failed_patterns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.1,
                max_tokens=1500,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a quantitative alpha reviewer. "
                            "Score each expression and return valid JSON only."
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._build_prompt(batch=batch, failed_patterns=failed_patterns),
                    },
                ],
            )
            content = response.choices[0].message.content or ""
            payload = json.loads(self._extract_json_block(content))
            return self._normalize_scores(payload, expected=[expression for expression, _ in batch])
        except Exception as exc:  # pragma: no cover - defensive network boundary
            LOGGER.warning("LLM scorer batch failed: %s", exc)
            self._cooldown_until = datetime.now(timezone.utc).timestamp() + 300
            return [
                {
                    "expression": expression,
                    "rationale_score": 6,
                    "novelty_score": 6,
                    "regime_score": 6,
                    "keep": True,
                }
                for expression, _ in batch
            ]

    def _build_prompt(self, batch: list[tuple[str, float]], failed_patterns: list[dict[str, Any]]) -> str:
        schema = {
            "scores": [
                {
                    "expression": batch[0][0] if batch else "rank(ts_rank(close, 20))",
                    "rationale_score": 7,
                    "novelty_score": 6,
                    "regime_score": 5,
                    "keep": True,
                }
            ]
        }
        compact_batch = [
            {"expression": expression, "ml_score": score}
            for expression, score in batch
        ]
        return (
            "Review the uncertain alpha candidates below.\n"
            "Score each one on a 0-10 scale for:\n"
            "1. Financial rationale strength\n"
            "2. Structural novelty versus failed patterns\n"
            "3. Likely regime robustness\n\n"
            f"Uncertain candidates:\n{json.dumps(compact_batch, ensure_ascii=True)}\n\n"
            f"Known failed patterns:\n{json.dumps(failed_patterns, ensure_ascii=True)}\n\n"
            "Return JSON only using this schema:\n"
            f"{json.dumps(schema, ensure_ascii=True)}"
        )

    def _normalize_scores(self, payload: Any, expected: list[str]) -> list[dict[str, Any]]:
        if not isinstance(payload, dict):
            return []
        items = payload.get("scores", [])
        if not isinstance(items, list):
            return []

        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            expression = str(item.get("expression", "")).strip()
            if not expression or expression not in expected or expression in seen:
                continue
            seen.add(expression)
            normalized.append(
                {
                    "expression": expression,
                    "rationale_score": self._bounded_int(item.get("rationale_score")),
                    "novelty_score": self._bounded_int(item.get("novelty_score")),
                    "regime_score": self._bounded_int(item.get("regime_score")),
                    "keep": bool(item.get("keep", False)),
                }
            )
        return normalized

    def _load_failed_patterns(self) -> list[dict[str, Any]]:
        path = self.artifact_dir / "failed_patterns.json"
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []
        compact: list[dict[str, Any]] = []
        for item in payload[:20]:
            if not isinstance(item, dict):
                continue
            compact.append(
                {
                    "expression": str(item.get("example_expression", "")).strip(),
                    "reason": str(item.get("rejection_reason", "")).strip(),
                    "signature": item.get("signature", []),
                }
            )
        return compact

    def _append_log(self, payload: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    @staticmethod
    def _bounded_int(value: Any) -> int:
        try:
            number = int(round(float(value)))
        except (TypeError, ValueError):
            return 0
        return max(0, min(10, number))

    @staticmethod
    def _extract_json_block(content: str) -> str:
        stripped = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            return '{"scores": []}'
        return stripped[start : end + 1]

    @staticmethod
    def _dedupe_preserve_order(items: Sequence[str]) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            ordered.append(item)
        return ordered
