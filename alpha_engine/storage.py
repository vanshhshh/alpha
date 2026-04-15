from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from alpha_engine.utils import AlphaCandidate


class SQLiteResultStore:
    def __init__(self, path: str) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS alpha_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                expression TEXT NOT NULL,
                generation INTEGER NOT NULL,
                origin TEXT,
                parent_a TEXT,
                parent_b TEXT,
                mutation_type TEXT,
                sharpe REAL,
                train_sharpe REAL,
                test_sharpe REAL,
                volatility REAL,
                mean_return REAL,
                correlation_penalty REAL,
                novelty_score REAL,
                stability_score REAL,
                regime_score REAL,
                concept_diversity_bonus REAL,
                failure_similarity_penalty REAL,
                overfit_penalty REAL,
                max_correlation REAL,
                turnover REAL,
                sub_universe_sharpe REAL,
                high_vol_sharpe REAL,
                low_vol_sharpe REAL,
                brain_fitness REAL,
                brain_passed INTEGER,
                research_valid INTEGER,
                near_miss_score REAL,
                brain_rejection_reason TEXT,
                concept_tag TEXT,
                cluster_id INTEGER,
                cluster_density REAL,
                best_regime TEXT,
                fitness REAL,
                is_valid INTEGER,
                rejection_reason TEXT
            )
            """
        )
        existing_columns = {row[1] for row in cursor.execute("PRAGMA table_info(alpha_results)").fetchall()}
        required_columns = {
            "train_sharpe": "REAL",
            "test_sharpe": "REAL",
            "concept_diversity_bonus": "REAL",
            "failure_similarity_penalty": "REAL",
            "overfit_penalty": "REAL",
            "concept_tag": "TEXT",
            "cluster_id": "INTEGER",
            "cluster_density": "REAL",
            "best_regime": "TEXT",
            "regime_score": "REAL",
            "max_correlation": "REAL",
            "turnover": "REAL",
            "sub_universe_sharpe": "REAL",
            "high_vol_sharpe": "REAL",
            "low_vol_sharpe": "REAL",
            "brain_fitness": "REAL",
            "brain_passed": "INTEGER",
            "research_valid": "INTEGER",
            "near_miss_score": "REAL",
            "brain_rejection_reason": "TEXT",
            "mutation_type": "TEXT",
        }
        for column_name, column_type in required_columns.items():
            if column_name not in existing_columns:
                cursor.execute(f"ALTER TABLE alpha_results ADD COLUMN {column_name} {column_type}")
        self.connection.commit()

    def save_candidates(self, candidates: list[AlphaCandidate]) -> None:
        rows = []
        for candidate in candidates:
            metrics = candidate.metrics
            parent_a, parent_b = candidate.parents if candidate.parents else (None, None)
            rows.append(
                (
                    candidate.expression,
                    candidate.generation,
                    candidate.origin,
                    parent_a,
                    parent_b,
                    candidate.metadata.get("mutation_type"),
                    metrics.sharpe if metrics else None,
                    metrics.train_sharpe if metrics else None,
                    metrics.test_sharpe if metrics else None,
                    metrics.volatility if metrics else None,
                    metrics.mean_return if metrics else None,
                    metrics.correlation_penalty if metrics else None,
                    metrics.novelty_score if metrics else None,
                    metrics.stability_score if metrics else None,
                    metrics.regime_score if metrics else None,
                    metrics.concept_diversity_bonus if metrics else None,
                    metrics.failure_similarity_penalty if metrics else None,
                    metrics.overfit_penalty if metrics else None,
                    metrics.max_correlation if metrics else None,
                    metrics.turnover if metrics else None,
                    metrics.sub_universe_sharpe if metrics else None,
                    metrics.high_vol_sharpe if metrics else None,
                    metrics.low_vol_sharpe if metrics else None,
                    metrics.brain_fitness if metrics else None,
                    int(bool(metrics.brain_passed)) if metrics else 0,
                    int(bool(metrics.research_valid)) if metrics else 0,
                    metrics.near_miss_score if metrics else None,
                    metrics.brain_rejection_reason if metrics else None,
                    metrics.concept_tag if metrics else None,
                    metrics.cluster_id if metrics else None,
                    metrics.cluster_density if metrics else None,
                    metrics.best_regime if metrics else None,
                    metrics.fitness if metrics else None,
                    int(bool(metrics.is_valid)) if metrics else 0,
                    metrics.rejection_reason if metrics else None,
                )
            )
        self.connection.executemany(
            """
            INSERT INTO alpha_results (
                expression,
                generation,
                origin,
                parent_a,
                parent_b,
                mutation_type,
                sharpe,
                train_sharpe,
                test_sharpe,
                volatility,
                mean_return,
                correlation_penalty,
                novelty_score,
                stability_score,
                regime_score,
                concept_diversity_bonus,
                failure_similarity_penalty,
                overfit_penalty,
                max_correlation,
                turnover,
                sub_universe_sharpe,
                high_vol_sharpe,
                low_vol_sharpe,
                brain_fitness,
                brain_passed,
                research_valid,
                near_miss_score,
                brain_rejection_reason,
                concept_tag,
                cluster_id,
                cluster_density,
                best_regime,
                fitness,
                is_valid,
                rejection_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.connection.commit()

    def export_csv(self, path: str) -> Path:
        export_path = Path(path).resolve()
        export_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.read_sql_query(
            "SELECT * FROM alpha_results ORDER BY generation ASC, fitness DESC",
            self.connection,
        )
        frame.to_csv(export_path, index=False)
        return export_path

    def close(self) -> None:
        self.connection.close()
