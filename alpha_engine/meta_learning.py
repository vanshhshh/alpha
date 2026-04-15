from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from alpha_engine.wq_brain_submitter import RemoteSubmissionResult
from alpha_engine.utils import (
    ALLOWED_OPERATORS,
    ALLOWED_VARIABLES,
    CONCEPT_TAGS,
    AlphaCandidate,
    EngineConfig,
    expression_token_set,
    infer_concept_tag,
)


def extract_structure_patterns(expression: str) -> set[str]:
    compact = expression.replace(" ", "")
    patterns: set[str] = set()
    if compact.startswith("rank("):
        patterns.add("rank_wrapped")
    if "?( " in compact or "?" in compact:
        patterns.add("conditional_alpha")
    if "-(close-vwap)" in compact or "-(close-ts_mean(close," in compact:
        patterns.add("mean_reversion_core")
    if "ts_rank(close," in compact or "delta(close," in compact:
        patterns.add("momentum_core")
    if "(volume/adv20)" in compact:
        patterns.add("volume_ratio")
    if "correlation(" in compact:
        patterns.add("correlation_signal")
    if "covariance(" in compact:
        patterns.add("covariance_signal")
    if "stddev(" in compact:
        patterns.add("volatility_signal")
    if "(vwap-close)*(volume/adv20)" in compact:
        patterns.add("hybrid_vwap_volume")
    if "ts_mean(ts_mean(" in compact:
        patterns.add("repeated_ts_mean")
    if "/(" in compact and ")/" in compact:
        patterns.add("nested_division")
    return patterns


class MetaLearningEngine:
    def __init__(self, path: str, config: EngineConfig) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.config = config
        self._ensure_schema()
        self.operator_score: dict[str, float] = {name: 0.0 for name in ALLOWED_OPERATORS}
        self.feature_score: dict[str, float] = {name: 0.0 for name in ALLOWED_VARIABLES}
        self.structure_score: dict[str, float] = {}
        self.concept_score: dict[str, float] = {name: 0.0 for name in CONCEPT_TAGS}
        self.refresh()

    def _ensure_schema(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS meta_stats (
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                score REAL NOT NULL,
                observations INTEGER NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (kind, name)
            )
            """
        )
        self.connection.commit()

    def refresh(self) -> None:
        cursor = self.connection.cursor()
        rows = cursor.execute("SELECT kind, name, score FROM meta_stats").fetchall()
        self.operator_score = {name: 0.0 for name in ALLOWED_OPERATORS}
        self.feature_score = {name: 0.0 for name in ALLOWED_VARIABLES}
        self.structure_score = {}
        self.concept_score = {name: 0.0 for name in CONCEPT_TAGS}
        for kind, name, score in rows:
            if kind == "operator":
                self.operator_score[name] = float(score)
            elif kind == "feature":
                self.feature_score[name] = float(score)
            elif kind == "structure":
                self.structure_score[name] = float(score)
            elif kind == "concept":
                self.concept_score[name] = float(score)

    def load_json_scores(self, path: str | Path | None = None) -> None:
        json_path = Path(path) if path is not None else self.config.operator_scores_path
        if not json_path.exists():
            return
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return

        cursor = self.connection.cursor()
        for kind, values in (
            ("operator", payload.get("operator_score", {})),
            ("feature", payload.get("feature_score", {})),
            ("structure", payload.get("structure_score", {})),
            ("concept", payload.get("concept_score", {})),
        ):
            if not isinstance(values, dict):
                continue
            for name, score in values.items():
                cursor.execute(
                    """
                    INSERT INTO meta_stats (kind, name, score, observations, updated_at)
                    VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(kind, name) DO UPDATE SET
                        score=excluded.score,
                        observations=MAX(meta_stats.observations, excluded.observations),
                        updated_at=CURRENT_TIMESTAMP
                    """,
                    (kind, str(name), float(score), 1),
                )
        self.connection.commit()
        self.refresh()

    def update_generation(self, candidates: list[AlphaCandidate]) -> None:
        deltas: list[tuple[str, str, float]] = []
        for candidate in candidates:
            reward = self._candidate_reward(candidate)
            tokens = expression_token_set(candidate.expression)
            concept_tag = candidate.metrics.concept_tag if candidate.metrics is not None else infer_concept_tag(candidate.expression)
            for operator in sorted(tokens & set(ALLOWED_OPERATORS)):
                deltas.append(("operator", operator, reward))
            for feature in sorted(tokens & set(ALLOWED_VARIABLES)):
                deltas.append(("feature", feature, reward))
            for pattern in extract_structure_patterns(candidate.expression):
                deltas.append(("structure", pattern, reward))
            deltas.append(("concept", concept_tag, reward))
        self._apply_deltas(deltas, blend=0.15)

    def update_submission_feedback(self, candidates: list[AlphaCandidate]) -> None:
        deltas: list[tuple[str, str, float]] = []
        for candidate in candidates:
            reward = self._submission_reward(candidate)
            tokens = expression_token_set(candidate.expression)
            concept_tag = candidate.metrics.concept_tag if candidate.metrics is not None else infer_concept_tag(candidate.expression)
            for operator in sorted(tokens & set(ALLOWED_OPERATORS)):
                deltas.append(("operator", operator, reward))
            for feature in sorted(tokens & set(ALLOWED_VARIABLES)):
                deltas.append(("feature", feature, reward))
            for pattern in extract_structure_patterns(candidate.expression):
                deltas.append(("structure", pattern, reward))
            deltas.append(("concept", concept_tag, reward))
        self._apply_deltas(deltas, blend=0.35)

    def update_remote_feedback(self, records: list[dict]) -> None:
        deltas: list[tuple[str, str, float]] = []
        for record in records:
            if not isinstance(record, dict):
                continue
            expression = str(record.get("expression", "")).strip()
            remote_payload = record.get("worldquant_brain")
            if not expression or not isinstance(remote_payload, dict):
                continue

            remote_result = RemoteSubmissionResult.from_dict(remote_payload)
            if remote_result.status in {"missing_credentials", "network_error", "biometric_required", "disabled", "skipped_local_gate"}:
                continue

            local_fitness = self._coerce_number(record.get("fitness"))
            local_sharpe = self._coerce_number(record.get("sharpe"))
            reward = remote_result.remote_quality_score(local_fitness=local_fitness, local_sharpe=local_sharpe)
            if abs(reward) <= 1e-9:
                continue

            tokens = expression_token_set(expression)
            concept_tag = str(record.get("concept_tag") or infer_concept_tag(expression))
            for operator in sorted(tokens & set(ALLOWED_OPERATORS)):
                deltas.append(("operator", operator, reward))
            for feature in sorted(tokens & set(ALLOWED_VARIABLES)):
                deltas.append(("feature", feature, reward))
            for pattern in extract_structure_patterns(expression):
                deltas.append(("structure", pattern, reward))
            deltas.append(("concept", concept_tag, reward))

            remote_reason = remote_result.primary_failure_reason()
            if remote_reason == "remote_low_sub_universe_sharpe":
                for pattern in extract_structure_patterns(expression):
                    deltas.append(("structure", pattern, reward - 0.80))
            elif remote_reason == "remote_turnover_high":
                for pattern in extract_structure_patterns(expression):
                    deltas.append(("structure", pattern, reward - 0.70))
            elif remote_reason is not None:
                for pattern in extract_structure_patterns(expression):
                    deltas.append(("structure", pattern, reward - 0.55))

        self._apply_deltas(deltas, blend=0.60)

    def apply_operator_hint(self, operator: str, direction: str) -> None:
        if operator not in ALLOWED_OPERATORS:
            return
        delta = 0.85 if direction == "boost" else -0.85
        self._apply_deltas([("operator", operator, delta)], blend=0.30)

    def apply_structure_hint(self, pattern: str, direction: str) -> None:
        normalized = str(pattern).strip()
        if not normalized:
            return
        delta = 0.70 if direction in {"boost", "explore"} else -0.70
        self._apply_deltas([("structure", normalized, delta)], blend=0.30)

    def apply_expression_hint(self, original: str, suggested: str) -> None:
        deltas: list[tuple[str, str, float]] = []
        for pattern in extract_structure_patterns(original):
            deltas.append(("structure", pattern, -0.60))
        for pattern in extract_structure_patterns(suggested):
            deltas.append(("structure", pattern, 0.60))
        for operator in sorted(expression_token_set(original) & set(ALLOWED_OPERATORS)):
            deltas.append(("operator", operator, -0.35))
        for operator in sorted(expression_token_set(suggested) & set(ALLOWED_OPERATORS)):
            deltas.append(("operator", operator, 0.35))
        concept = infer_concept_tag(suggested)
        deltas.append(("concept", concept, 0.25))
        self._apply_deltas(deltas, blend=0.25)

    def _apply_deltas(self, deltas: list[tuple[str, str, float]], blend: float) -> None:
        if not deltas:
            return
        cursor = self.connection.cursor()
        for kind, name, delta in deltas:
            current = cursor.execute(
                "SELECT score, observations FROM meta_stats WHERE kind = ? AND name = ?",
                (kind, name),
            ).fetchone()
            if current is None:
                score = float(delta)
                observations = 1
            else:
                prev_score, prev_obs = current
                observations = int(prev_obs) + 1
                score = ((1.0 - blend) * float(prev_score)) + (blend * float(delta))
            cursor.execute(
                """
                INSERT INTO meta_stats (kind, name, score, observations, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(kind, name) DO UPDATE SET
                    score=excluded.score,
                    observations=excluded.observations,
                    updated_at=CURRENT_TIMESTAMP
                """,
                (kind, name, score, observations),
            )
        self.connection.commit()
        self.refresh()

    def _submission_reward(self, candidate: AlphaCandidate) -> float:
        metrics = candidate.metrics
        if metrics is None:
            return 0.0
        reward = (
            (0.40 * metrics.brain_fitness)
            + (0.25 * metrics.sharpe)
            + (0.20 * metrics.test_sharpe)
            + (0.15 * metrics.novelty_score)
        )
        return float(max(0.50, min(2.0, reward)))

    def _candidate_reward(self, candidate: AlphaCandidate) -> float:
        metrics = candidate.metrics
        if metrics is None:
            return -1.0
        if not metrics.is_valid:
            penalty = -0.65
            if metrics.rejection_reason in {"overfit_train_test_gap", "weak_test_sharpe"}:
                penalty -= 0.25
            return penalty
        reward = (
            (0.35 * metrics.train_sharpe)
            + (0.45 * metrics.test_sharpe)
            + (0.20 * metrics.regime_score)
            + (0.15 * metrics.novelty_score)
            - (0.20 * metrics.overfit_penalty)
            - (0.10 * metrics.correlation_penalty)
        )
        if metrics.research_valid:
            reward += 0.20 * metrics.near_miss_score
        if metrics.brain_passed:
            reward += 0.20
        return float(max(-1.5, min(1.5, reward / 3.0)))

    def operator_weight(self, operator: str) -> float:
        return max(0.20, 1.0 + self.operator_score.get(operator, 0.0))

    def feature_weight(self, feature: str) -> float:
        return max(0.20, 1.0 + self.feature_score.get(feature, 0.0))

    def structure_weight(self, structure: str) -> float:
        return max(0.20, 1.0 + self.structure_score.get(structure, 0.0))

    def concept_weight(self, concept: str) -> float:
        return max(0.20, 1.0 + self.concept_score.get(concept, 0.0))

    def expression_prior(self, expression: str) -> float:
        tokens = expression_token_set(expression)
        operators = [self.operator_score.get(token, 0.0) for token in tokens if token in ALLOWED_OPERATORS]
        features = [self.feature_score.get(token, 0.0) for token in tokens if token in ALLOWED_VARIABLES]
        structures = [self.structure_score.get(pattern, 0.0) for pattern in extract_structure_patterns(expression)]
        concept = infer_concept_tag(expression)
        concept_score = self.concept_score.get(concept, 0.0)
        values = operators + features + structures + [concept_score]
        if not values:
            return 0.0
        return float(sum(values) / len(values))

    @staticmethod
    def _coerce_number(value) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number

    def export_scores(self, path: str | Path | None = None) -> Path:
        json_path = Path(path) if path is not None else self.config.operator_scores_path
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "operator_score": self.operator_score,
            "feature_score": self.feature_score,
            "structure_score": self.structure_score,
            "concept_score": self.concept_score,
        }
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return json_path

    def close(self) -> None:
        self.connection.close()
