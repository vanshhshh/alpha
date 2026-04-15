from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from pathlib import Path

import numpy as np

from alpha_engine.correlation import compute_correlation_matrix
from alpha_engine.meta_learning import extract_structure_patterns
from alpha_engine.utils import (
    ALLOWED_OPERATORS,
    ALLOWED_VARIABLES,
    EngineConfig,
    MemoryRecord,
    expression_token_set,
    infer_concept_tag,
    jaccard_distance,
)
from alpha_engine.wq_brain_submitter import RemoteSubmissionResult


def build_failure_signature(expression: str) -> tuple[str, ...]:
    tokens = expression_token_set(expression)
    signature_tokens = sorted(tokens & (set(ALLOWED_OPERATORS) | set(ALLOWED_VARIABLES)))
    structure_tokens = sorted(extract_structure_patterns(expression))
    return tuple(signature_tokens + structure_tokens)


class AlphaMemory:
    def __init__(self, path: str, config: EngineConfig) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.connection = sqlite3.connect(self.path)
        self._ensure_schema()
        self.records: list[MemoryRecord] = []
        self.failed_records: list[MemoryRecord] = []
        self.success_records: list[MemoryRecord] = []
        self.failure_signatures: Counter[tuple[str, ...]] = Counter()
        self.success_signatures: Counter[tuple[str, ...]] = Counter()
        self.overfit_signatures: Counter[tuple[str, ...]] = Counter()
        self.failure_reason_counts: Counter[str] = Counter()
        self.operator_failure_counts: Counter[str] = Counter()
        self.operator_success_counts: Counter[str] = Counter()
        self.structure_failure_counts: Counter[str] = Counter()
        self.structure_success_counts: Counter[str] = Counter()
        self.concept_failure_counts: Counter[str] = Counter()
        self.concept_success_counts: Counter[str] = Counter()
        self.refresh()

    def _ensure_schema(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS alpha_memory (
                expression TEXT PRIMARY KEY,
                concept_tag TEXT,
                fitness REAL,
                train_sharpe REAL,
                test_sharpe REAL,
                rejection_reason TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS remote_feedback (
                expression TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                remote_status TEXT,
                remote_submitted INTEGER,
                remote_sharpe REAL,
                remote_fitness REAL,
                remote_turnover REAL,
                remote_sub_universe_sharpe REAL,
                remote_rejection_reason TEXT,
                remote_checks_json TEXT,
                submit_checks_json TEXT,
                error TEXT,
                PRIMARY KEY (expression, submitted_at)
            )
            """
        )
        self.connection.commit()

    def refresh(self) -> None:
        cursor = self.connection.cursor()
        rows = cursor.execute(
            """
            SELECT expression, concept_tag, fitness, train_sharpe, test_sharpe, rejection_reason
            FROM alpha_memory
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (self.config.max_memory_records,),
        ).fetchall()
        self.records = [
            MemoryRecord(
                expression=row[0],
                concept_tag=row[1] or infer_concept_tag(row[0]),
                fitness=float(row[2] or 0.0),
                train_sharpe=float(row[3] or 0.0),
                test_sharpe=float(row[4] or 0.0),
                rejection_reason=row[5],
            )
            for row in rows
        ]
        remote_feedback_rows = cursor.execute(
            """
            SELECT expression, remote_submitted, remote_fitness, remote_sharpe, remote_rejection_reason
            FROM remote_feedback
            ORDER BY submitted_at DESC
            LIMIT ?
            """,
            (self.config.max_memory_records,),
        ).fetchall()
        remote_records = [
            MemoryRecord(
                expression=row[0],
                concept_tag=infer_concept_tag(row[0]),
                fitness=float(row[2] if row[2] is not None else (1.0 if row[1] else -1.0)),
                train_sharpe=float(row[3] if row[3] is not None else 0.0),
                test_sharpe=float(row[3] if row[3] is not None else 0.0),
                rejection_reason=None if bool(row[1]) else (row[4] or "remote_feedback_failure"),
            )
            for row in remote_feedback_rows
        ]

        local_failed_records = [
            record
            for record in self.records
            if record.rejection_reason is not None or record.fitness < 0.0 or record.test_sharpe < 0.0
        ]
        local_success_records = [
            record
            for record in self.records
            if record.rejection_reason is None and record.fitness > 0.75 and record.test_sharpe > 0.0
        ]
        remote_failed_records = [
            record
            for record in remote_records
            if record.rejection_reason is not None or record.fitness < 0.0 or record.test_sharpe < 0.0
        ]
        remote_success_records = [
            record
            for record in remote_records
            if record.rejection_reason is None and record.fitness > 0.75 and record.test_sharpe > 0.0
        ]
        self.failed_records = local_failed_records + remote_failed_records
        self.success_records = local_success_records + remote_success_records
        self.failure_signatures = Counter(build_failure_signature(record.expression) for record in self.failed_records)
        self.success_signatures = Counter(build_failure_signature(record.expression) for record in self.success_records)
        self.overfit_signatures = Counter(
            build_failure_signature(record.expression)
            for record in self.failed_records
            if record.rejection_reason == "overfit_train_test_gap"
        )
        self.failure_reason_counts = Counter(
            record.rejection_reason or "historical_failure"
            for record in self.failed_records
        )
        self.operator_failure_counts = Counter()
        self.operator_success_counts = Counter()
        self.structure_failure_counts = Counter()
        self.structure_success_counts = Counter()
        self.concept_failure_counts = Counter(record.concept_tag for record in self.failed_records)
        self.concept_success_counts = Counter(record.concept_tag for record in self.success_records)

        for record in self.failed_records:
            tokens = expression_token_set(record.expression)
            structures = extract_structure_patterns(record.expression)
            self.operator_failure_counts.update(tokens & set(ALLOWED_OPERATORS))
            self.structure_failure_counts.update(structures)
        for record in self.success_records:
            tokens = expression_token_set(record.expression)
            structures = extract_structure_patterns(record.expression)
            self.operator_success_counts.update(tokens & set(ALLOWED_OPERATORS))
            self.structure_success_counts.update(structures)

    def load_json_memory(
        self,
        best_path: str | Path | None = None,
        failed_path: str | Path | None = None,
    ) -> None:
        self._load_failed_patterns_json(failed_path or self.config.failed_patterns_path)
        self._load_best_alphas_json(best_path or self.config.best_alphas_path)
        self.refresh()

    def _load_best_alphas_json(self, path: str | Path) -> None:
        json_path = Path(path)
        if not json_path.exists():
            return
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if not isinstance(payload, list):
            return

        rows = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            expression = str(item.get("expression", "")).strip()
            if not expression:
                continue
            concept_tag = str(item.get("concept_tag") or infer_concept_tag(expression))
            rows.append(
                (
                    expression,
                    concept_tag,
                    self._coerce_json_number(item.get("fitness"), default=0.0),
                    self._coerce_json_number(item.get("train_sharpe"), default=0.0),
                    self._coerce_json_number(item.get("test_sharpe"), default=0.0),
                    None,
                )
            )
        if rows:
            self._upsert_rows(rows)

    def _load_failed_patterns_json(self, path: str | Path) -> None:
        json_path = Path(path)
        if not json_path.exists():
            return
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if not isinstance(payload, list):
            return

        rows = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            expression = str(item.get("example_expression", "")).strip()
            if not expression:
                continue
            concept_tag = str(item.get("concept_tag") or infer_concept_tag(expression))
            rows.append(
                (
                    expression,
                    concept_tag,
                    self._coerce_json_number(item.get("fitness"), default=-1.0),
                    self._coerce_json_number(item.get("train_sharpe"), default=0.0),
                    self._coerce_json_number(item.get("test_sharpe"), default=0.0),
                    str(item.get("rejection_reason", "historical_failure")),
                )
            )
        if rows:
            self._upsert_rows(rows)

    def _upsert_rows(self, rows: list[tuple[str, str, float, float, float, str | None]]) -> None:
        cursor = self.connection.cursor()
        for row in rows:
            expression, concept_tag, fitness, train_sharpe, test_sharpe, rejection_reason = row
            existing = cursor.execute(
                """
                SELECT fitness, rejection_reason
                FROM alpha_memory
                WHERE expression = ?
                """,
                (expression,),
            ).fetchone()
            if existing is not None and not self._should_replace_record(
                existing_fitness=float(existing[0] or 0.0),
                existing_rejection=existing[1],
                new_fitness=float(fitness),
                new_rejection=rejection_reason,
            ):
                continue
            cursor.execute(
                """
                INSERT INTO alpha_memory (
                    expression,
                    concept_tag,
                    fitness,
                    train_sharpe,
                    test_sharpe,
                    rejection_reason,
                    updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(expression) DO UPDATE SET
                    concept_tag=excluded.concept_tag,
                    fitness=excluded.fitness,
                    train_sharpe=excluded.train_sharpe,
                    test_sharpe=excluded.test_sharpe,
                    rejection_reason=excluded.rejection_reason,
                    updated_at=CURRENT_TIMESTAMP
                """,
                row,
            )
        self.connection.commit()

    def ingest_candidates(self, candidates) -> None:
        rows = []
        for candidate in candidates:
            metrics = candidate.metrics
            concept_tag = metrics.concept_tag if metrics is not None else infer_concept_tag(candidate.expression)
            rows.append(
                (
                    candidate.expression,
                    concept_tag,
                    float(metrics.fitness) if metrics is not None else float("-inf"),
                    float(metrics.train_sharpe) if metrics is not None else 0.0,
                    float(metrics.test_sharpe) if metrics is not None else 0.0,
                    metrics.rejection_reason if metrics is not None else "missing_metrics",
                )
            )
        self._upsert_rows(rows)
        self.refresh()

    def ingest_remote_feedback(self, records: list[dict]) -> list[dict]:
        new_records: list[dict] = []
        cursor = self.connection.cursor()
        rows_to_upsert: list[tuple[str, str, float, float, float, str | None]] = []

        for record in records:
            if not isinstance(record, dict):
                continue
            expression = str(record.get("expression", "")).strip()
            submitted_at = str(record.get("submitted_at", "")).strip()
            remote_payload = record.get("worldquant_brain")
            if not expression or not submitted_at or not isinstance(remote_payload, dict):
                continue

            exists = cursor.execute(
                """
                SELECT 1
                FROM remote_feedback
                WHERE expression = ? AND submitted_at = ?
                """,
                (expression, submitted_at),
            ).fetchone()
            if exists is not None:
                continue

            remote_result = RemoteSubmissionResult.from_dict(remote_payload)
            remote_reason = remote_result.primary_failure_reason()
            cursor.execute(
                """
                INSERT INTO remote_feedback (
                    expression,
                    submitted_at,
                    remote_status,
                    remote_submitted,
                    remote_sharpe,
                    remote_fitness,
                    remote_turnover,
                    remote_sub_universe_sharpe,
                    remote_rejection_reason,
                    remote_checks_json,
                    submit_checks_json,
                    error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    expression,
                    submitted_at,
                    remote_result.status,
                    int(bool(remote_result.submitted)),
                    remote_result.remote_sharpe,
                    remote_result.remote_fitness,
                    remote_result.remote_turnover,
                    remote_result.remote_sub_universe_sharpe,
                    remote_reason,
                    json.dumps(remote_result.remote_checks, ensure_ascii=True) if remote_result.remote_checks is not None else None,
                    json.dumps(remote_result.submit_checks, ensure_ascii=True) if remote_result.submit_checks is not None else None,
                    remote_result.error,
                ),
            )

            memory_row = self._remote_record_to_memory_row(record, remote_result)
            if memory_row is not None:
                rows_to_upsert.append(memory_row)
            new_records.append(record)

        self.connection.commit()
        if rows_to_upsert:
            self._upsert_rows(rows_to_upsert)
        self.refresh()
        return new_records

    def _remote_record_to_memory_row(
        self,
        record: dict,
        remote_result: RemoteSubmissionResult,
    ) -> tuple[str, str, float, float, float, str | None] | None:
        if remote_result.status in {"missing_credentials", "network_error", "biometric_required", "disabled", "skipped_local_gate"}:
            return None
        if remote_result.status == "already_submitted":
            return None

        expression = str(record.get("expression", "")).strip()
        concept_tag = str(record.get("concept_tag") or infer_concept_tag(expression))
        local_sharpe = self._coerce_json_number(record.get("sharpe"), default=0.0)
        local_fitness = self._coerce_json_number(record.get("fitness"), default=0.0)
        remote_reason = remote_result.primary_failure_reason()

        if remote_result.submitted:
            fitness = remote_result.remote_fitness
            if fitness is None:
                fitness = max(1.0, local_fitness if local_fitness is not None else 1.0)
            remote_sharpe = remote_result.remote_sharpe
            if remote_sharpe is None:
                remote_sharpe = local_sharpe if local_sharpe is not None else 0.0
            return (
                expression,
                concept_tag,
                float(fitness),
                float(local_sharpe if local_sharpe is not None else remote_sharpe),
                float(remote_sharpe),
                None,
            )

        penalty_fitness = remote_result.remote_fitness
        if penalty_fitness is None:
            penalty_fitness = -abs(local_fitness if local_fitness is not None else 0.75)
        else:
            penalty_fitness = -abs(penalty_fitness)
        remote_sharpe = remote_result.remote_sharpe
        if remote_sharpe is None:
            remote_sharpe = -(abs(local_sharpe if local_sharpe is not None else 0.5))
        else:
            remote_sharpe = -(abs(remote_sharpe))
        return (
            expression,
            concept_tag,
            float(penalty_fitness),
            float(local_sharpe if local_sharpe is not None else 0.0),
            float(remote_sharpe),
            remote_reason or "remote_failed",
        )

    def failure_similarity_penalty(self, expression: str, concept_tag: str) -> float:
        if not self.failed_records:
            return 0.0

        candidate_tokens = expression_token_set(expression)
        candidate_signature = build_failure_signature(expression)
        signature_penalty = 0.0
        if candidate_signature in self.failure_signatures:
            signature_penalty += min(1.0, 0.20 * self.failure_signatures[candidate_signature])
        if candidate_signature in self.overfit_signatures:
            signature_penalty += min(0.8, 0.25 * self.overfit_signatures[candidate_signature])

        similarities: list[float] = []
        for record in self.failed_records:
            structural_similarity = 1.0 - jaccard_distance(candidate_tokens, expression_token_set(record.expression))
            if structural_similarity < self.config.memory_similarity_threshold:
                continue
            concept_bonus = 0.15 if record.concept_tag == concept_tag else 0.0
            overfit_bonus = 0.15 if record.rejection_reason == "overfit_train_test_gap" else 0.0
            similarities.append(min(1.0, structural_similarity + concept_bonus + overfit_bonus))

        direct_penalty = float(sum(sorted(similarities, reverse=True)[:3]) / min(3, len(similarities))) if similarities else 0.0
        return float(min(1.5, direct_penalty + signature_penalty))

    def concept_counts(self) -> dict[str, int]:
        counts = Counter(record.concept_tag for record in self.success_records)
        return dict(counts)

    def concept_memory_bonus(self, concept_tag: str) -> float:
        success_counts = Counter(record.concept_tag for record in self.success_records)
        failure_counts = Counter(record.concept_tag for record in self.failed_records)
        success_count = success_counts.get(concept_tag, 0)
        failure_count = failure_counts.get(concept_tag, 0)
        success_rarity = 1.0 / (1.0 + success_count)
        failure_caution = 1.0 / (1.0 + failure_count)
        return float(min(1.0, (0.7 * success_rarity) + (0.3 * failure_caution)))

    def operator_generation_weight(self, operator: str) -> float:
        return self._relative_generation_weight(
            self.operator_failure_counts.get(operator, 0),
            self.operator_success_counts.get(operator, 0),
        )

    def structure_generation_weight(self, structure: str) -> float:
        return self._relative_generation_weight(
            self.structure_failure_counts.get(structure, 0),
            self.structure_success_counts.get(structure, 0),
        )

    def concept_generation_weight(self, concept_tag: str) -> float:
        return self._relative_generation_weight(
            self.concept_failure_counts.get(concept_tag, 0),
            self.concept_success_counts.get(concept_tag, 0),
        )

    def template_generation_weight(self, template_type: str) -> float:
        concept_map = {
            "momentum": "momentum",
            "reversal": "reversal",
            "volume": "volume",
            "volatility": "volatility",
            "hybrid": "hybrid",
        }
        structure_map = {
            "momentum": "momentum_core",
            "reversal": "mean_reversion_core",
            "volume": "volume_ratio",
            "volatility": "volatility_signal",
            "hybrid": "hybrid_vwap_volume",
        }
        concept_weight = self.concept_generation_weight(concept_map.get(template_type, "hybrid"))
        structure_weight = self.structure_generation_weight(structure_map.get(template_type, "rank_wrapped"))
        return float(max(0.10, concept_weight * structure_weight))

    def expression_generation_penalty(self, expression: str) -> float:
        if not self.failed_records:
            return 0.0

        tokens = expression_token_set(expression)
        structures = extract_structure_patterns(expression)
        signature = build_failure_signature(expression)

        failure_signature_count = self.failure_signatures.get(signature, 0)
        success_signature_count = self.success_signatures.get(signature, 0)
        signature_penalty = min(
            0.65,
            float(failure_signature_count) / max(1.0, 1.0 + float(failure_signature_count) + (0.75 * float(success_signature_count))),
        )
        operator_penalties = [
            min(
                0.45,
                self.operator_failure_counts.get(operator, 0)
                / max(1.0, self.operator_failure_counts.get(operator, 0) + self.operator_success_counts.get(operator, 0) + 1.0),
            )
            for operator in tokens & set(ALLOWED_OPERATORS)
        ]
        structure_penalties = [
            min(
                0.55,
                self.structure_failure_counts.get(structure, 0)
                / max(1.0, self.structure_failure_counts.get(structure, 0) + self.structure_success_counts.get(structure, 0) + 1.0),
            )
            for structure in structures
        ]

        operator_penalty = float(np.mean(operator_penalties)) if operator_penalties else 0.0
        structure_penalty = float(np.mean(structure_penalties)) if structure_penalties else 0.0
        concept_penalty = min(
            0.35,
            self.concept_failure_counts.get(infer_concept_tag(expression), 0)
            / max(
                1.0,
                self.concept_failure_counts.get(infer_concept_tag(expression), 0)
                + self.concept_success_counts.get(infer_concept_tag(expression), 0)
                + 1.0,
            ),
        )
        return float(min(1.0, signature_penalty + (0.35 * operator_penalty) + (0.45 * structure_penalty) + (0.20 * concept_penalty)))

    def should_avoid_expression(self, expression: str) -> bool:
        return self.expression_generation_penalty(expression) >= 0.85

    def best_seed_expressions(self, limit: int) -> list[str]:
        ordered = sorted(
            self.success_records,
            key=lambda record: (record.test_sharpe, record.fitness),
            reverse=True,
        )
        expressions: list[str] = []
        seen: set[str] = set()
        for record in ordered:
            if record.expression in seen:
                continue
            seen.add(record.expression)
            expressions.append(record.expression)
            if len(expressions) >= limit:
                break
        return expressions

    def export_json_artifacts(self, best_candidates) -> tuple[Path, Path, Path]:
        best_payload = []
        for candidate in best_candidates:
            if candidate.metrics is None:
                continue
            best_payload.append(
                {
                    "expression": candidate.expression,
                    "concept_tag": candidate.metrics.concept_tag,
                    "fitness": self._json_number(candidate.metrics.fitness),
                    "train_sharpe": self._json_number(candidate.metrics.train_sharpe),
                    "test_sharpe": self._json_number(candidate.metrics.test_sharpe),
                    "brain_fitness": self._json_number(candidate.metrics.brain_fitness),
                    "turnover": self._json_number(candidate.metrics.turnover),
                    "sub_universe_sharpe": self._json_number(candidate.metrics.sub_universe_sharpe),
                }
            )

        failed_payload = []
        for signature, count in self.failure_signatures.most_common(50):
            matching = next(
                (record for record in self.failed_records if build_failure_signature(record.expression) == signature),
                None,
            )
            failed_payload.append(
                {
                    "signature": list(signature),
                    "count": count,
                    "example_expression": matching.expression if matching is not None else "",
                    "concept_tag": matching.concept_tag if matching is not None else "hybrid",
                    "fitness": self._json_number(matching.fitness if matching is not None else -1.0),
                    "train_sharpe": self._json_number(matching.train_sharpe if matching is not None else 0.0),
                    "test_sharpe": self._json_number(matching.test_sharpe if matching is not None else 0.0),
                    "rejection_reason": matching.rejection_reason if matching is not None else "historical_failure",
                    "operator_failure_counts": {
                        operator: self.operator_failure_counts.get(operator, 0)
                        for operator in sorted(expression_token_set(matching.expression) & set(ALLOWED_OPERATORS))
                    } if matching is not None else {},
                    "structure_failure_counts": {
                        structure: self.structure_failure_counts.get(structure, 0)
                        for structure in sorted(extract_structure_patterns(matching.expression))
                    } if matching is not None else {},
                }
            )

        self.config.best_alphas_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.best_alphas_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
        self.config.failed_patterns_path.write_text(json.dumps(failed_payload, indent=2), encoding="utf-8")
        correlation_path = self._export_correlation_stats(best_candidates)
        return self.config.best_alphas_path, self.config.failed_patterns_path, correlation_path

    def _export_correlation_stats(self, candidates) -> Path:
        valid_candidates = [candidate for candidate in candidates if candidate.daily_returns is not None]
        corr_matrix = compute_correlation_matrix(valid_candidates)
        pair_payload: list[dict[str, float | str]] = []
        upper_triangle: list[float] = []
        if not corr_matrix.empty:
            labels = list(corr_matrix.columns)
            for left_index, left_label in enumerate(labels):
                for right_index in range(left_index + 1, len(labels)):
                    right_label = labels[right_index]
                    corr_value = float(corr_matrix.loc[left_label, right_label])
                    upper_triangle.append(corr_value)
                    pair_payload.append(
                        {
                            "left_expression": valid_candidates[left_index].expression,
                            "right_expression": valid_candidates[right_index].expression,
                            "correlation": corr_value,
                        }
                    )
        pair_payload.sort(key=lambda item: float(item["correlation"]), reverse=True)
        payload = {
            "candidate_count": len(valid_candidates),
            "avg_abs_correlation": self._json_number(float(np.mean(upper_triangle))) if upper_triangle else 0.0,
            "max_abs_correlation": self._json_number(float(np.max(upper_triangle))) if upper_triangle else 0.0,
            "top_pairs": pair_payload[:20],
        }
        self.config.correlation_stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.config.correlation_stats_path

    @staticmethod
    def _json_number(value: float | int | None) -> float | None:
        if value is None:
            return None
        number = float(value)
        if not math.isfinite(number):
            return None
        return number

    @staticmethod
    def _coerce_json_number(value, default: float) -> float:
        if value is None:
            return default
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(number):
            return default
        return number

    @staticmethod
    def _should_replace_record(
        existing_fitness: float,
        existing_rejection: str | None,
        new_fitness: float,
        new_rejection: str | None,
    ) -> bool:
        existing_success = existing_rejection is None and math.isfinite(existing_fitness)
        new_success = new_rejection is None and math.isfinite(new_fitness)
        if new_success and not existing_success:
            return True
        if existing_success and not new_success:
            return False
        return new_fitness >= existing_fitness

    @staticmethod
    def _relative_generation_weight(
        failure_count: int,
        success_count: int,
        min_weight: float = 0.15,
        max_weight: float = 1.75,
    ) -> float:
        raw = (1.0 + (0.60 * float(success_count))) / (1.0 + float(failure_count))
        return float(max(min_weight, min(max_weight, raw)))

    def close(self) -> None:
        self.connection.close()
