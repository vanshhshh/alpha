from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from alpha_engine.utils import (
    ALLOWED_OPERATORS,
    ALLOWED_VARIABLES,
    CONCEPT_TAGS,
    AlphaCandidate,
    ClusterState,
    EngineConfig,
    expression_token_set,
    infer_concept_tag,
)


class AlphaEmbeddingEngine:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def annotate_candidates(
        self,
        candidates: list[AlphaCandidate],
        reference_candidates: list[AlphaCandidate] | None = None,
    ) -> ClusterState:
        reference_candidates = reference_candidates or []
        combined = [
            candidate
            for candidate in candidates + reference_candidates
            if candidate.metrics is not None and candidate.metrics.is_valid and candidate.daily_returns is not None
        ]
        if not combined:
            return ClusterState()

        if len(combined) == 1:
            candidate = combined[0]
            assert candidate.metrics is not None
            candidate.metrics.cluster_id = 0
            candidate.metrics.cluster_density = 1.0
            candidate.metrics.novelty_score = 1.0
            candidate.metadata["cluster_center_distance"] = 0.0
            candidate.metadata["cluster_novelty"] = 1.0
            return ClusterState(
                assignments={candidate.expression: 0},
                densities={0: 1.0},
                distances={candidate.expression: 0.0},
                novelty={candidate.expression: 1.0},
            )

        matrix = np.vstack([self._vectorize_candidate(candidate) for candidate in combined])
        scaled = StandardScaler().fit_transform(matrix)

        if scaled.shape[1] > 1 and len(combined) > 2:
            n_components = min(8, scaled.shape[1], len(combined) - 1)
            embedded = PCA(n_components=n_components, random_state=self.config.random_state).fit_transform(scaled)
        else:
            embedded = scaled

        cluster_count = min(
            self.config.max_clusters,
            max(self.config.min_clusters, int(np.sqrt(len(combined)))),
            len(combined),
        )
        if cluster_count <= 1:
            labels = np.zeros(len(combined), dtype=int)
            centers = np.asarray([embedded.mean(axis=0)], dtype=float)
        else:
            model = KMeans(
                n_clusters=cluster_count,
                random_state=self.config.random_state,
                n_init=10,
            ).fit(embedded)
            labels = model.labels_
            centers = model.cluster_centers_

        counts = Counter(int(label) for label in labels)
        densities = {cluster_id: count / len(combined) for cluster_id, count in counts.items()}
        density_values = np.array(list(densities.values()), dtype=float)
        median_density = float(np.median(density_values)) if len(density_values) > 0 else 0.0
        crowded_clusters = {
            cluster_id for cluster_id, density in densities.items() if density > (median_density * 1.20)
        }
        scarce_clusters = {
            cluster_id for cluster_id, density in densities.items() if density < (median_density * 0.80)
        }

        assignments: dict[str, int] = {}
        distances: dict[str, float] = {}
        novelty: dict[str, float] = {}
        per_cluster_distances: dict[int, list[float]] = {}
        for row_index, label in enumerate(labels):
            cluster_id = int(label)
            center = centers[cluster_id]
            distance = float(np.linalg.norm(embedded[row_index] - center))
            per_cluster_distances.setdefault(cluster_id, []).append(distance)
            distances[combined[row_index].expression] = distance

        for row_index, (candidate, label) in enumerate(zip(combined, labels)):
            cluster_id = int(label)
            assignments[candidate.expression] = cluster_id
            cluster_distances = per_cluster_distances.get(cluster_id, [])
            cluster_distance = distances[candidate.expression]
            if len(cluster_distances) <= 1:
                novelty_score = 1.0
            else:
                scale = float(np.percentile(cluster_distances, 90))
                if scale <= 1e-12:
                    scale = max(cluster_distances) if cluster_distances else 1.0
                novelty_score = float(np.clip(cluster_distance / max(scale, 1e-12), 0.0, 1.0))
            novelty[candidate.expression] = novelty_score
            if candidate.metrics is not None:
                candidate.metrics.cluster_id = cluster_id
                candidate.metrics.cluster_density = float(densities.get(cluster_id, 1.0))
                candidate.metadata["precluster_novelty"] = float(candidate.metrics.novelty_score)
                candidate.metrics.novelty_score = novelty_score
                candidate.metadata["cluster_center_distance"] = cluster_distance
                candidate.metadata["cluster_novelty"] = novelty_score
            if embedded.shape[1] >= 2:
                candidate.metadata["embedding_x"] = float(embedded[row_index][0])
                candidate.metadata["embedding_y"] = float(embedded[row_index][1])

        return ClusterState(
            assignments=assignments,
            densities=densities,
            distances=distances,
            novelty=novelty,
            scarce_clusters=scarce_clusters,
            crowded_clusters=crowded_clusters,
        )

    def _vectorize_candidate(self, candidate: AlphaCandidate) -> np.ndarray:
        assert candidate.metrics is not None
        tokens = expression_token_set(candidate.expression)
        operator_features = np.array([1.0 if operator in tokens else 0.0 for operator in ALLOWED_OPERATORS], dtype=float)
        raw_features = np.array([1.0 if feature in tokens else 0.0 for feature in ALLOWED_VARIABLES], dtype=float)
        concept_features = np.array(
            [
                1.0
                if candidate.metrics.concept_tag == concept
                else 0.0
                for concept in CONCEPT_TAGS
            ],
            dtype=float,
        )
        operator_count = float(sum(1 for token in tokens if token in ALLOWED_OPERATORS))
        expression_length = float(len(candidate.expression))
        metric_features = np.array(
            [
                candidate.metrics.train_sharpe,
                candidate.metrics.test_sharpe,
                candidate.metrics.volatility,
                candidate.metrics.stability_score,
                candidate.metrics.regime_score,
                candidate.metrics.max_correlation,
                candidate.metrics.turnover,
                candidate.metrics.sub_universe_sharpe,
                operator_count,
                expression_length,
            ],
            dtype=float,
        )
        behavior = self._sample_behavior(candidate.daily_returns.to_numpy(dtype=float))
        return np.concatenate([operator_features, raw_features, concept_features, metric_features, behavior])

    def _sample_behavior(self, returns: np.ndarray) -> np.ndarray:
        if len(returns) == 0:
            return np.zeros(self.config.embedding_behavior_points, dtype=float)
        clean = np.nan_to_num(returns, nan=0.0, posinf=0.0, neginf=0.0)
        if len(clean) == 1:
            return np.repeat(clean[0], self.config.embedding_behavior_points)
        positions = np.linspace(0, len(clean) - 1, self.config.embedding_behavior_points)
        indices = np.arange(len(clean))
        return np.interp(positions, indices, clean)
