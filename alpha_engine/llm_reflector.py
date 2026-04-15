from __future__ import annotations

"""LLM-guided reflection over evaluated alpha batches."""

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
    REFLECTION_INTERVAL_MINUTES,
    build_openai_client,
    groq_enabled,
)

LOGGER = logging.getLogger(__name__)


class LLMReflector:
    """Reflect on passed and failed alphas, then feed suggestions into meta-learning."""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.artifact_dir = Path(artifact_dir).resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.artifact_dir / "llm_reflections.jsonl"
        self.interval_seconds = int(REFLECTION_INTERVAL_MINUTES * 60)
        self._last_reflection_at = self._load_last_reflection_time()

    def reflect_on_batch(self, passed: list[dict], failed: list[dict]) -> dict[str, Any]:
        """Request compact structural guidance from the LLM for the latest batch."""

        if not groq_enabled():
            return self._empty_reflection()
        if not passed and not failed:
            return self._empty_reflection()

        now = time.time()
        if self._last_reflection_at is not None and (now - self._last_reflection_at) < self.interval_seconds:
            LOGGER.info("LLM reflection skipped due to %s-minute rate limit.", REFLECTION_INTERVAL_MINUTES)
            return self._empty_reflection()

        try:
            self._last_reflection_at = now
            client = build_openai_client()
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                temperature=0.2,
                max_tokens=1200,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a quantitative alpha research reviewer. "
                            "Return valid JSON only and do not add markdown."
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._build_prompt(passed=passed[:5], failed=failed[:10]),
                    },
                ],
            )
            content = response.choices[0].message.content or ""
            reflection = self._parse_reflection(content)
            self._append_log(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "passed_count": len(passed[:5]),
                    "failed_count": len(failed[:10]),
                    "reflection": reflection,
                }
            )
            return reflection
        except Exception as exc:  # pragma: no cover - defensive network boundary
            LOGGER.warning("LLM reflection failed: %s", exc)
            return self._empty_reflection()

    def push_to_meta_learning(self, reflection: dict[str, Any], meta_learner) -> None:
        """Translate reflection output into meta-learning updates."""

        if not reflection or meta_learner is None:
            return

        try:
            for item in reflection.get("operator_recommendations", []):
                operator = str(item.get("operator", "")).strip()
                direction = str(item.get("direction", "")).strip().lower()
                if operator and direction in {"boost", "penalize"}:
                    meta_learner.apply_operator_hint(operator, direction)

            for pattern in reflection.get("structural_patterns_to_avoid", []):
                normalized = str(pattern).strip()
                if normalized:
                    meta_learner.apply_structure_hint(normalized, "penalize")

            for pattern in reflection.get("structural_patterns_to_explore", []):
                normalized = str(pattern).strip()
                if normalized:
                    meta_learner.apply_structure_hint(normalized, "boost")

            for mutation in reflection.get("specific_mutations", []):
                original = str(mutation.get("original", "")).strip()
                suggested = str(mutation.get("suggested", "")).strip()
                if original and suggested:
                    meta_learner.apply_expression_hint(original, suggested)
        except Exception as exc:  # pragma: no cover - defensive integration boundary
            LOGGER.warning("Failed to push LLM reflection into meta-learning: %s", exc)

    def _build_prompt(self, passed: list[dict], failed: list[dict]) -> str:
        schema = {
            "operator_recommendations": [
                {"operator": "ts_rank", "direction": "boost", "reason": "example"}
            ],
            "structural_patterns_to_avoid": ["rank(ts_rank(close, 5))"],
            "structural_patterns_to_explore": ["rank(correlation(returns, volume, 20))"],
            "specific_mutations": [
                {
                    "original": "rank(ts_rank(close, 5))",
                    "suggested": "rank(ts_rank((close - ts_delay(close, 20)), 60))",
                    "rationale": "example",
                }
            ],
        }
        return (
            "Review the latest alpha batch and suggest practical search-direction updates.\n\n"
            "Use the compact alpha summaries below.\n"
            f"Passed alphas:\n{json.dumps(passed, ensure_ascii=True)}\n\n"
            f"Failed alphas:\n{json.dumps(failed, ensure_ascii=True)}\n\n"
            "Focus on which operators to boost or penalize, what structures to avoid, what structures to explore, "
            "and concrete mutation suggestions for weak expressions.\n"
            f"{FAST_EXPRESSION_REFERENCE}\n\n"
            f"{ENGINE_COMPATIBILITY_NOTE}\n\n"
            "Return JSON only with this exact schema shape:\n"
            f"{json.dumps(schema, ensure_ascii=True)}"
        )

    def _parse_reflection(self, content: str) -> dict[str, Any]:
        try:
            payload = json.loads(self._extract_json_block(content))
        except json.JSONDecodeError:
            LOGGER.warning("LLM reflection returned invalid JSON.")
            return self._empty_reflection()
        return self._normalize_reflection(payload)

    def _normalize_reflection(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return self._empty_reflection()

        recommendations = []
        for item in payload.get("operator_recommendations", []):
            if not isinstance(item, dict):
                continue
            operator = str(item.get("operator", "")).strip()
            direction = str(item.get("direction", "")).strip().lower()
            reason = str(item.get("reason", "")).strip()
            if operator and direction in {"boost", "penalize"}:
                recommendations.append(
                    {"operator": operator, "direction": direction, "reason": reason}
                )

        def _normalize_string_list(items: Any) -> list[str]:
            if not isinstance(items, list):
                return []
            return [str(item).strip() for item in items if str(item).strip()]

        mutations = []
        for item in payload.get("specific_mutations", []):
            if not isinstance(item, dict):
                continue
            original = str(item.get("original", "")).strip()
            suggested = str(item.get("suggested", "")).strip()
            rationale = str(item.get("rationale", "")).strip()
            if original and suggested:
                mutations.append(
                    {
                        "original": original,
                        "suggested": suggested,
                        "rationale": rationale,
                    }
                )

        return {
            "operator_recommendations": recommendations,
            "structural_patterns_to_avoid": _normalize_string_list(payload.get("structural_patterns_to_avoid", [])),
            "structural_patterns_to_explore": _normalize_string_list(payload.get("structural_patterns_to_explore", [])),
            "specific_mutations": mutations,
        }

    def _append_log(self, payload: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    def _load_last_reflection_time(self) -> float | None:
        if not self.log_path.exists():
            return None
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            if not lines:
                return None
            last_line = json.loads(lines[-1])
            timestamp = str(last_line.get("timestamp", "")).strip()
            if not timestamp:
                return None
            return datetime.fromisoformat(timestamp.replace("Z", "+00:00")).timestamp()
        except Exception:
            return None

    @staticmethod
    def _extract_json_block(content: str) -> str:
        stripped = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start == -1 or end == -1 or end < start:
            return "{}"
        return stripped[start : end + 1]

    @staticmethod
    def _empty_reflection() -> dict[str, Any]:
        return {
            "operator_recommendations": [],
            "structural_patterns_to_avoid": [],
            "structural_patterns_to_explore": [],
            "specific_mutations": [],
        }
