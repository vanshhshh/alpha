from __future__ import annotations

"""Grounded LLM hypothesis generation using the engine's own memory artifacts."""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from alpha_engine.llm_config import (
    ENGINE_COMPATIBILITY_NOTE,
    FAST_EXPRESSION_REFERENCE,
    GROQ_MODEL,
    HYPOTHESIS_CACHE_MINUTES,
    build_openai_client,
    groq_enabled,
)

LOGGER = logging.getLogger(__name__)


class LLMHypothesisGenerator:
    """Generate hypothesis-driven alpha expressions conditioned on local memory."""

    def __init__(self, parser, artifact_dir: str | Path) -> None:
        self.parser = parser
        self.artifact_dir = Path(artifact_dir).resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.artifact_dir / "llm_hypotheses.jsonl"
        self.cache_seconds = int(HYPOTHESIS_CACHE_MINUTES * 60)
        self._cache_until = 0.0
        self._cached_payload: list[dict[str, str]] = []

    def generate_hypotheses(self, n: int = 10) -> list[str]:
        """Return up to ``n`` validated hypothesis expressions."""

        if n <= 0:
            return []
        if self._cached_payload and time.time() < self._cache_until:
            return [item["expression"] for item in self._cached_payload[:n]]
        if not groq_enabled():
            return []

        context = self._load_context()
        try:
            client = build_openai_client()
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.35,
                max_tokens=1600,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a quantitative researcher generating WorldQuant-style Fast Expression alpha "
                            "hypotheses. Return JSON only and do not add markdown."
                        ),
                    },
                    {"role": "user", "content": self._build_prompt(context=context, n=n)},
                ],
            )
            content = response.choices[0].message.content or ""
            payload = self._parse_payload(content)
            validated = self._validate_payload(payload, limit=n)
            self._cached_payload = validated
            self._cache_until = time.time() + self.cache_seconds
            self._append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "requested": n,
                    "generated": len(validated),
                    "hypotheses": validated,
                }
            )
            return [item["expression"] for item in validated]
        except Exception as exc:  # pragma: no cover - defensive network boundary
            LOGGER.warning("LLM hypothesis generation failed: %s", exc)
            self._cached_payload = []
            self._cache_until = time.time() + 300
            return []

    def get_hypothesis_expressions(self) -> list[str]:
        """Return cached or freshly generated hypothesis expressions."""

        if self._cached_payload and time.time() < self._cache_until:
            return [item["expression"] for item in self._cached_payload]
        return self.generate_hypotheses()

    def _load_context(self) -> dict[str, Any]:
        failed_patterns = self._read_json(self.artifact_dir / "failed_patterns.json")
        operator_scores = self._read_json(self.artifact_dir / "operator_scores.json")
        best_alphas = self._read_json(self.artifact_dir / "best_alphas.json")

        failed_summary = []
        if isinstance(failed_patterns, list):
            ranked_failed = sorted(
                [item for item in failed_patterns if isinstance(item, dict)],
                key=lambda item: (
                    self._coerce_number(item.get("count"), 0.0),
                    -self._coerce_number(item.get("fitness"), 0.0),
                ),
                reverse=True,
            )
            for item in ranked_failed[:20]:
                failed_summary.append(
                    {
                        "expression": str(item.get("example_expression", "")).strip(),
                        "reason": str(item.get("rejection_reason", "")).strip(),
                        "signature": item.get("signature", []),
                    }
                )

        operator_summary = {"best": [], "worst": []}
        if isinstance(operator_scores, dict):
            raw_scores = operator_scores.get("operator_score", {})
            if isinstance(raw_scores, dict):
                ranked = sorted(
                    (
                        (str(name), self._coerce_number(score, 0.0))
                        for name, score in raw_scores.items()
                    ),
                    key=lambda item: item[1],
                    reverse=True,
                )
                operator_summary["best"] = [{"operator": name, "score": score} for name, score in ranked[:10]]
                operator_summary["worst"] = [{"operator": name, "score": score} for name, score in ranked[-10:]]

        best_summary = []
        if isinstance(best_alphas, list):
            ranked_best = sorted(
                [item for item in best_alphas if isinstance(item, dict)],
                key=lambda item: self._coerce_number(item.get("fitness", item.get("brain_fitness")), 0.0),
                reverse=True,
            )
            for item in ranked_best[:5]:
                best_summary.append(
                    {
                        "expression": str(item.get("expression", "")).strip(),
                        "fitness": self._coerce_number(item.get("fitness", item.get("brain_fitness")), 0.0),
                        "sharpe": self._coerce_number(item.get("sharpe"), 0.0),
                    }
                )

        return {
            "failed_patterns": failed_summary,
            "operator_scores": operator_summary,
            "best_alphas": best_summary,
        }

    def _build_prompt(self, context: dict[str, Any], n: int) -> str:
        schema = {
            "hypotheses": [
                {
                    "expression": "rank(correlation(returns, volume, 20))",
                    "rationale": "example",
                    "category": "momentum",
                }
            ]
        }
        return (
            f"Use the engine's memory context below to generate {n} novel alpha hypotheses.\n\n"
            "Requirements:\n"
            "- Avoid failed patterns.\n"
            "- Favor operators with stronger historical scores.\n"
            "- Stay structurally different from current best alphas.\n"
            "- Ground each expression in a stated financial rationale such as momentum, mean reversion, volatility, or volume.\n"
            "- Return compact, valid alpha expressions only.\n\n"
            f"Failed patterns (avoid):\n{json.dumps(context['failed_patterns'], ensure_ascii=True)}\n\n"
            f"Operator score guidance:\n{json.dumps(context['operator_scores'], ensure_ascii=True)}\n\n"
            f"Current best alphas (do not closely copy):\n{json.dumps(context['best_alphas'], ensure_ascii=True)}\n\n"
            f"{FAST_EXPRESSION_REFERENCE}\n\n"
            f"{ENGINE_COMPATIBILITY_NOTE}\n\n"
            "Return JSON only with this schema:\n"
            f"{json.dumps(schema, ensure_ascii=True)}"
        )

    def _parse_payload(self, content: str) -> Any:
        try:
            return json.loads(self._extract_json_block(content))
        except json.JSONDecodeError:
            LOGGER.warning("LLM hypothesis response was not valid JSON.")
            return {"hypotheses": []}

    def _validate_payload(self, payload: Any, limit: int) -> list[dict[str, str]]:
        if not isinstance(payload, dict):
            return []
        items = payload.get("hypotheses", [])
        if not isinstance(items, list):
            return []

        validated: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in items:
            if len(validated) >= limit:
                break
            if not isinstance(item, dict):
                continue
            expression = str(item.get("expression", "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            category = str(item.get("category", "")).strip() or "unspecified"
            if not expression:
                continue
            try:
                normalized = self.parser.to_brain_expression(expression)
            except Exception:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            validated.append(
                {
                    "expression": normalized,
                    "rationale": rationale,
                    "category": category,
                }
            )
        return validated

    def _append_log(self, payload: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    @staticmethod
    def _read_json(path: Path) -> Any:
        if not path.exists():
            return [] if path.suffix == ".json" else {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []

    @staticmethod
    def _extract_json_block(content: str) -> str:
        stripped = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            return '{"hypotheses": []}'
        return stripped[start : end + 1]

    @staticmethod
    def _coerce_number(value: Any, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number
