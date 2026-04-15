from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from alpha_engine.meta_learning import extract_structure_patterns
from alpha_engine.parser import (
    AlphaParseError,
    BinaryNode,
    CallNode,
    CompareNode,
    IfElseNode,
    NumberNode,
    UnaryNode,
)
from alpha_engine.utils import ALLOWED_OPERATORS, CONCEPT_TAGS, EngineConfig, expression_token_set, infer_concept_tag


@dataclass(slots=True)
class TrainingRecord:
    expression: str
    concept_tag: str
    fitness: float
    passed: bool


class MLAlphaScorer:
    def __init__(self, config: EngineConfig, parser) -> None:
        self.config = config
        self.parser = parser
        self.model: Pipeline | None = None
        self.training_records: list[TrainingRecord] = []
        self.operator_stats: dict[str, tuple[float, float]] = {}
        self.structure_stats: dict[str, tuple[float, float]] = {}
        self.concept_stats: dict[str, tuple[float, float]] = {}

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def train(
        self,
        best_path: str | Path | None = None,
        failed_path: str | Path | None = None,
    ) -> bool:
        if not self.config.ml_score_enabled:
            self.model = None
            self.training_records = []
            return False

        records = self._load_training_records(
            best_path or self.config.best_alphas_path,
            failed_path or self.config.failed_patterns_path,
        )
        if len(records) < self.config.ml_min_train_records:
            self.model = None
            self.training_records = records
            self.operator_stats = {}
            self.structure_stats = {}
            self.concept_stats = {}
            return False

        self.training_records = records
        self._build_history_stats(records)

        features: list[list[float]] = []
        targets: list[float] = []
        for record in records:
            vector = self._feature_vector(record.expression)
            if vector is None:
                continue
            features.append(vector)
            targets.append(float(record.fitness))

        if len(features) < self.config.ml_min_train_records:
            self.model = None
            return False

        estimator = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "mlp",
                    MLPRegressor(
                        hidden_layer_sizes=self.config.ml_hidden_layer_sizes,
                        activation="relu",
                        solver="lbfgs",
                        alpha=1e-3,
                        max_iter=400,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )
        estimator.fit(np.asarray(features, dtype=np.float64), np.asarray(targets, dtype=np.float64))
        self.model = estimator
        return True

    def predict(self, expression: str, parsed_expression=None) -> float | None:
        if not self.is_ready:
            return None
        vector = self._feature_vector(expression, parsed_expression=parsed_expression)
        if vector is None:
            return None
        prediction = float(self.model.predict(np.asarray([vector], dtype=np.float64))[0])
        if not math.isfinite(prediction):
            return None
        return prediction

    def should_skip(self, expression: str, parsed_expression=None) -> tuple[bool, float | None]:
        prediction = self.predict(expression, parsed_expression=parsed_expression)
        if prediction is None:
            return False, None
        return prediction < self.config.ml_score_threshold, prediction

    def _load_training_records(self, best_path: str | Path, failed_path: str | Path) -> list[TrainingRecord]:
        deduped: dict[str, TrainingRecord] = {}
        for record in self._load_best_alpha_records(best_path):
            deduped[record.expression] = record
        for record in self._load_failed_pattern_records(failed_path):
            existing = deduped.get(record.expression)
            if existing is None or record.fitness > existing.fitness:
                deduped[record.expression] = record
        return list(deduped.values())

    def _load_best_alpha_records(self, path: str | Path) -> list[TrainingRecord]:
        payload = self._read_json_list(path)
        records: list[TrainingRecord] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            expression = str(item.get("expression", "")).strip()
            if not expression:
                continue
            fitness = self._coerce_number(item.get("fitness"), default=None)
            if fitness is None:
                fitness = self._coerce_number(item.get("brain_fitness"), default=0.5)
            if fitness is None:
                continue
            records.append(
                TrainingRecord(
                    expression=expression,
                    concept_tag=str(item.get("concept_tag") or infer_concept_tag(expression)),
                    fitness=float(fitness),
                    passed=True,
                )
            )
        return records

    def _load_failed_pattern_records(self, path: str | Path) -> list[TrainingRecord]:
        payload = self._read_json_list(path)
        records: list[TrainingRecord] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            expression = str(item.get("example_expression", "")).strip()
            if not expression:
                continue
            fitness = self._coerce_number(item.get("fitness"), default=-1.0)
            records.append(
                TrainingRecord(
                    expression=expression,
                    concept_tag=str(item.get("concept_tag") or infer_concept_tag(expression)),
                    fitness=float(fitness if fitness is not None else -1.0),
                    passed=False,
                )
            )
        return records

    @staticmethod
    def _read_json_list(path: str | Path) -> list:
        json_path = Path(path)
        if not json_path.exists():
            return []
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []
        return payload if isinstance(payload, list) else []

    @staticmethod
    def _coerce_number(value, default: float | None) -> float | None:
        if value is None:
            return default
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    def _build_history_stats(self, records: list[TrainingRecord]) -> None:
        operator_values: dict[str, list[float]] = {}
        operator_passes: dict[str, list[float]] = {}
        structure_values: dict[str, list[float]] = {}
        structure_passes: dict[str, list[float]] = {}
        concept_values: dict[str, list[float]] = {concept: [] for concept in CONCEPT_TAGS}
        concept_passes: dict[str, list[float]] = {concept: [] for concept in CONCEPT_TAGS}

        for record in records:
            tokens = expression_token_set(record.expression)
            structures = extract_structure_patterns(record.expression)
            for operator in tokens & set(ALLOWED_OPERATORS):
                operator_values.setdefault(operator, []).append(record.fitness)
                operator_passes.setdefault(operator, []).append(1.0 if record.passed else 0.0)
            for structure in structures:
                structure_values.setdefault(structure, []).append(record.fitness)
                structure_passes.setdefault(structure, []).append(1.0 if record.passed else 0.0)
            concept_values.setdefault(record.concept_tag, []).append(record.fitness)
            concept_passes.setdefault(record.concept_tag, []).append(1.0 if record.passed else 0.0)

        self.operator_stats = {
            name: (float(np.mean(values)), float(np.mean(operator_passes.get(name, [0.0]))))
            for name, values in operator_values.items()
            if values
        }
        self.structure_stats = {
            name: (float(np.mean(values)), float(np.mean(structure_passes.get(name, [0.0]))))
            for name, values in structure_values.items()
            if values
        }
        self.concept_stats = {
            name: (
                float(np.mean(values)) if values else 0.0,
                float(np.mean(concept_passes.get(name, [0.0]))) if concept_passes.get(name) else 0.0,
            )
            for name, values in concept_values.items()
        }

    def _feature_vector(self, expression: str, parsed_expression=None) -> list[float] | None:
        try:
            parsed = parsed_expression if parsed_expression is not None else self.parser.parse(expression)
        except AlphaParseError:
            return None

        operator_count = 0
        lookbacks: list[int] = []
        for _, node in parsed.walk():
            if isinstance(node, (CallNode, BinaryNode, UnaryNode, CompareNode, IfElseNode)):
                operator_count += 1
            if isinstance(node, NumberNode):
                lookbacks.append(int(node.value))

        concept_tag = infer_concept_tag(expression)
        tokens = expression_token_set(expression)
        structures = extract_structure_patterns(expression)

        avg_operator_fit, avg_operator_success = self._aggregate_stats(tokens & set(ALLOWED_OPERATORS), self.operator_stats)
        avg_structure_fit, avg_structure_success = self._aggregate_stats(structures, self.structure_stats)
        concept_fit, concept_success = self.concept_stats.get(concept_tag, (0.0, 0.0))

        lookback_array = np.asarray(lookbacks, dtype=np.float64) if lookbacks else np.asarray([], dtype=np.float64)
        vector = [
            float(operator_count),
            float(len(tokens & set(ALLOWED_OPERATORS))),
            float(parsed.depth()),
            float(parsed.node_count()),
            float(len(expression)),
            float(len(lookbacks)),
            float(lookback_array.mean()) if lookbacks else 0.0,
            float(lookback_array.max()) if lookbacks else 0.0,
            float(lookback_array.min()) if lookbacks else 0.0,
            float(len(set(lookbacks))),
            float(concept_fit),
            float(concept_success),
            float(avg_operator_fit),
            float(avg_operator_success),
            float(avg_structure_fit),
            float(avg_structure_success),
        ]
        vector.extend(1.0 if concept_tag == concept else 0.0 for concept in CONCEPT_TAGS)
        return vector

    @staticmethod
    def _aggregate_stats(items, stats: dict[str, tuple[float, float]]) -> tuple[float, float]:
        values = [stats[item] for item in items if item in stats]
        if not values:
            return 0.0, 0.0
        fits = [value[0] for value in values]
        successes = [value[1] for value in values]
        return float(np.mean(fits)), float(np.mean(successes))
