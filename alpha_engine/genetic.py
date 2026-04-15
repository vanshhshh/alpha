from __future__ import annotations

import re
from collections import Counter

from alpha_engine.memory import AlphaMemory
from alpha_engine.meta_learning import MetaLearningEngine
from alpha_engine.parser import (
    BinaryNode,
    CallNode,
    CompareNode,
    ExpressionNode,
    IfElseNode,
    NumberNode,
    UnaryNode,
    VariableNode,
    clone_and_replace,
)
from alpha_engine.utils import (
    ALLOWED_TIME_OPERATORS,
    ALLOWED_VARIABLES,
    AlphaCandidate,
    ClusterState,
    EngineConfig,
    LOOKBACKS,
    PREFERRED_LOOKBACKS,
    get_rng,
    infer_concept_tag,
)


class GeneticEngine:
    def __init__(self, config: EngineConfig, parser) -> None:
        self.config = config
        self.parser = parser
        self.rng = get_rng(config.random_state)
        self._memory_context: AlphaMemory | None = None

    def initialize_population(
        self,
        llm_expressions: list[str],
        research_expressions: list[str] | None = None,
        meta_learning: MetaLearningEngine | None = None,
        memory: AlphaMemory | None = None,
        market_regime: str | None = None,
    ) -> list[AlphaCandidate]:
        population: list[AlphaCandidate] = []
        seen: set[str] = set()

        def add_expression(
            expression: str,
            origin: str,
            parents: tuple[str, str] | None = None,
            mutation_type: str | None = None,
        ) -> None:
            normalized = self._normalize_expression(expression)
            if normalized is None or normalized in seen:
                return
            seen.add(normalized)
            metadata: dict[str, str] = {}
            if mutation_type is not None:
                metadata["mutation_type"] = mutation_type
                metadata["child_expression"] = normalized
                if parents is not None:
                    metadata["parent_expression"] = parents[0] if parents[0] == parents[1] else " || ".join(parents)
            population.append(
                AlphaCandidate(
                    expression=normalized,
                    generation=0,
                    origin=origin,
                    parents=parents,
                    metadata=metadata,
                )
            )

        for expression in llm_expressions:
            add_expression(expression, "llm")

        for expression in research_expressions or []:
            add_expression(expression, "research")

        if memory is not None:
            for expression in memory.best_seed_expressions(self.config.seed_from_memory_count):
                add_expression(expression, "memory")

        base_pool = [candidate.expression for candidate in population]
        mutation_budget = min(self.config.best_mutation_count, max(0, self.config.population_size - len(population)))
        for expression in base_pool[:mutation_budget]:
            mutated, mutation_type = self.mutate(
                expression,
                intensity=1,
                meta_learning=meta_learning,
                exploration_ratio=0.25,
                regime_label=market_regime,
                memory=memory,
            )
            if mutated is not None:
                add_expression(
                    mutated,
                    "memory_mutation",
                    parents=(expression, expression),
                    mutation_type=mutation_type,
                )

        attempts = 0
        while len(population) < self.config.population_size and attempts < self.config.population_size * 50:
            attempts += 1
            expression = self.random_expression(
                meta_learning=meta_learning,
                exploration_ratio=0.85,
                regime_label=market_regime,
                memory=memory,
            )
            add_expression(expression, "template")

        fill_attempts = 0
        while len(population) < self.config.population_size and fill_attempts < self.config.population_size * 120:
            fill_attempts += 1
            seed_pool = [candidate.expression for candidate in population] or self._fallback_expression_candidates(
                meta_learning=meta_learning,
                memory=memory,
            )
            if not seed_pool:
                break
            base_expression = self.rng.choice(seed_pool)
            mutated, mutation_type = self.mutate(
                base_expression,
                intensity=2 if self.rng.random() < 0.35 else 1,
                meta_learning=meta_learning,
                exploration_ratio=1.0,
                regime_label=market_regime,
                memory=memory,
            )
            if mutated is not None:
                add_expression(
                    mutated,
                    "template_mutation",
                    parents=(base_expression, base_expression),
                    mutation_type=mutation_type,
                )
                continue
            for fallback_expression in self._fallback_expression_candidates(meta_learning=meta_learning, memory=memory):
                before = len(population)
                add_expression(fallback_expression, "template")
                if len(population) > before:
                    break

        return population[: self.config.population_size]

    def select_parents(
        self,
        candidates: list[AlphaCandidate],
        cluster_state: ClusterState | None = None,
        market_regime: str | None = None,
    ) -> list[AlphaCandidate]:
        del cluster_state
        valid = [
            candidate
            for candidate in candidates
            if candidate.metrics and candidate.metrics.is_valid and candidate.daily_returns is not None
        ]
        valid.sort(
            key=lambda candidate: (
                self._regime_parent_score(candidate, market_regime),
                candidate.metrics.brain_fitness,
                candidate.metrics.sharpe,
                candidate.metrics.novelty_score,
            ),
            reverse=True,
        )
        if not valid:
            return []

        selected: list[AlphaCandidate] = []
        seen: set[str] = set()
        target_count = min(self.config.guided_parent_count, len(valid))
        for candidate in valid:
            if candidate.expression in seen:
                continue
            selected.append(candidate)
            seen.add(candidate.expression)
            if len(selected) >= target_count:
                break
        return selected

    def breed_next_generation(
        self,
        selected: list[AlphaCandidate],
        generation: int,
        target_size: int | None = None,
        meta_learning: MetaLearningEngine | None = None,
        cluster_state: ClusterState | None = None,
        exploration_ratio: float = 0.5,
        regime_label: str | None = None,
        memory: AlphaMemory | None = None,
    ) -> list[AlphaCandidate]:
        target_size = target_size or self.config.population_size
        if not selected:
            return [
                AlphaCandidate(
                    expression=self.random_expression(
                        meta_learning=meta_learning,
                        exploration_ratio=1.0,
                        regime_label=regime_label,
                        memory=memory,
                    ),
                    generation=generation,
                    origin="reseed",
                )
                for _ in range(target_size)
            ]

        ordered = self.select_parents(selected, cluster_state=cluster_state, market_regime=regime_label) or selected
        next_population: list[AlphaCandidate] = []
        seen: set[str] = set()

        for candidate in ordered[: min(self.config.elite_count, target_size)]:
            next_population.append(
                AlphaCandidate(
                    expression=candidate.expression,
                    generation=generation,
                    origin="elite",
                    parents=(candidate.expression, candidate.expression),
                    metadata={
                        "mutation_type": "elite_copy",
                        "parent_expression": candidate.expression,
                        "child_expression": candidate.expression,
                    },
                )
            )
            seen.add(candidate.expression)

        attempts = 0
        while len(next_population) < target_size and attempts < target_size * 80:
            attempts += 1
            if len(ordered) >= 2 and self.rng.random() < 0.35:
                parent_a, parent_b = self._sample_diverse_parents(ordered, cluster_state, market_regime=regime_label)
                expression, mutation_type = self.crossover(
                    parent_a.expression,
                    parent_b.expression,
                    meta_learning=meta_learning,
                    memory=memory,
                )
                origin = "guided_crossover"
                parents = (parent_a.expression, parent_b.expression)
                if expression is not None and self.rng.random() < 0.55:
                    refined_expression, refined_type = self.mutate(
                        expression,
                        intensity=1,
                        source_candidate=parent_a if self.rng.random() < 0.5 else parent_b,
                        meta_learning=meta_learning,
                        exploration_ratio=exploration_ratio,
                        regime_label=regime_label,
                        memory=memory,
                    )
                    if refined_expression is not None:
                        expression = refined_expression
                        mutation_type = f"{mutation_type}+{refined_type}"
                        origin = "guided_refine"
            else:
                parent = self._weighted_parent_choice(ordered, cluster_state, market_regime=regime_label)
                expression, mutation_type = self.mutate(
                    parent.expression,
                    intensity=self._mutation_intensity(parent),
                    source_candidate=parent,
                    meta_learning=meta_learning,
                    exploration_ratio=exploration_ratio,
                    regime_label=regime_label,
                    memory=memory,
                )
                origin = "guided_mutation"
                parents = (parent.expression, parent.expression)

            if expression is None or expression in seen:
                continue
            seen.add(expression)
            next_population.append(
                AlphaCandidate(
                    expression=expression,
                    generation=generation,
                    origin=origin,
                    parents=parents,
                    metadata={
                        "mutation_type": mutation_type,
                        "parent_expression": parents[0] if parents[0] == parents[1] else " || ".join(parents),
                        "child_expression": expression,
                    },
                )
            )

        best_parent = ordered[0]
        while len(next_population) < target_size:
            expression, mutation_type = self.mutate(
                best_parent.expression,
                intensity=1,
                source_candidate=best_parent,
                meta_learning=meta_learning,
                exploration_ratio=max(0.15, exploration_ratio * 0.5),
                regime_label=regime_label,
                memory=memory,
            )
            if expression is None or expression in seen:
                expression = self.random_expression(meta_learning=meta_learning, exploration_ratio=0.35, regime_label=regime_label, memory=memory)
                mutation_type = "fallback_template"
            if expression in seen:
                continue
            seen.add(expression)
            next_population.append(
                AlphaCandidate(
                    expression=expression,
                    generation=generation,
                    origin="guided_fallback",
                    parents=(best_parent.expression, best_parent.expression),
                    metadata={
                        "mutation_type": mutation_type,
                        "parent_expression": best_parent.expression,
                        "child_expression": expression,
                    },
                )
            )

        return next_population[:target_size]

    def random_expression(
        self,
        meta_learning: MetaLearningEngine | None = None,
        target_concept: str | None = None,
        exploration_ratio: float = 0.5,
        regime_label: str | None = None,
        memory: AlphaMemory | None = None,
    ) -> str:
        for _ in range(32):
            concept = target_concept or self._sample_target_concept([], meta_learning, exploration_ratio, regime_label, memory)
            normalized = self._sample_structured_template_expression(concept, meta_learning, memory)
            if normalized is not None and self._accept_expression(normalized, memory):
                return normalized
        for fallback_expression in self._fallback_expression_candidates(
            meta_learning=meta_learning,
            memory=memory,
            target_concept=target_concept,
        ):
            if fallback_expression is not None:
                return fallback_expression
        normalized = self._normalize_expression("rank(stddev(returns, 60))")
        if normalized is not None:
            return normalized
        raise RuntimeError("Unable to generate a clean pattern-driven alpha.")

    def crossover(
        self,
        parent_a: str,
        parent_b: str,
        meta_learning: MetaLearningEngine | None = None,
        memory: AlphaMemory | None = None,
    ) -> tuple[str | None, str]:
        try:
            payload_a = self._extract_payload(self.parser.parse(parent_a))
            payload_b = self._extract_payload(self.parser.parse(parent_b))
        except Exception:
            return None, "combine_failed"

        candidate_expressions = [
            ("combine_add", f"rank(({payload_a.to_string()} + {payload_b.to_string()}))"),
            ("combine_multiply", f"rank(({payload_a.to_string()} * {payload_b.to_string()}))"),
        ]
        if meta_learning is not None:
            candidate_expressions.sort(key=lambda item: meta_learning.expression_prior(item[1]), reverse=True)
        else:
            self.rng.shuffle(candidate_expressions)

        for mutation_type, expression in candidate_expressions:
            normalized = self._normalize_expression(expression)
            if normalized is not None and self._accept_expression(normalized, memory):
                return normalized, mutation_type
        return None, "combine_failed"

    def mutate(
        self,
        expression: str,
        intensity: int = 1,
        source_candidate: AlphaCandidate | None = None,
        meta_learning: MetaLearningEngine | None = None,
        cluster_state: ClusterState | None = None,
        exploration_ratio: float = 0.5,
        regime_label: str | None = None,
        memory: AlphaMemory | None = None,
    ) -> tuple[str | None, str]:
        del cluster_state
        try:
            root = self.parser.parse(expression)
        except Exception:
            return None, "parse_failure"

        payload = self._extract_payload(root)
        source_concept = (
            source_candidate.metrics.concept_tag
            if source_candidate is not None and source_candidate.metrics is not None
            else infer_concept_tag(expression)
        )
        strategies = self._strategy_pool(source_candidate, exploration_ratio)
        mutated_payload = payload.clone()
        applied_mutations: list[str] = []
        previous_memory = self._memory_context
        self._memory_context = memory
        try:
            for _ in range(max(1, intensity)):
                mutation_type, strategy = self.rng.choice(strategies)
                candidate_payload = strategy(mutated_payload, source_concept, meta_learning, regime_label)
                if candidate_payload is not None:
                    mutated_payload = candidate_payload
                    applied_mutations.append(mutation_type)
        finally:
            self._memory_context = previous_memory

        normalized = self._normalize_expression(f"rank({mutated_payload.to_string()})")
        mutation_label = "+".join(applied_mutations) if applied_mutations else "mutation_noop"
        if normalized is None or normalized == expression or not self._accept_expression(normalized, memory):
            return None, mutation_label
        return normalized, mutation_label

    def _strategy_pool(
        self,
        source_candidate: AlphaCandidate | None,
        exploration_ratio: float,
    ):
        strategies: list[tuple[str, object]] = [
            ("change_lookback", self._parameter_mutation),
            ("change_lookback", self._parameter_mutation),
            ("operator_swap", self._operator_mutation),
            ("add_normalization", self._normalization_mutation),
            ("sign_flip", self._sign_flip_mutation),
            ("primitive_swap", self._primitive_mutation),
        ]
        if source_candidate is not None and source_candidate.metrics is not None:
            if source_candidate.metrics.max_correlation > self.config.correlation_threshold:
                strategies.append(("add_normalization", self._normalization_mutation))
            if source_candidate.metrics.novelty_score < 0.45:
                strategies.append(("operator_swap", self._operator_mutation))
            if source_candidate.metrics.sharpe < 0.0:
                strategies.append(("sign_flip", self._sign_flip_mutation))
        if exploration_ratio > 0.55:
            strategies.append(("primitive_swap", self._primitive_mutation))
        return strategies

    def _mutation_intensity(self, candidate: AlphaCandidate) -> int:
        if candidate.metrics is None:
            return 1
        intensity = 1
        if candidate.metrics.max_correlation > self.config.correlation_threshold:
            intensity += 1
        if candidate.metrics.novelty_score < 0.45:
            intensity += 1
        return min(2, intensity)

    def _sample_diverse_parents(
        self,
        ordered: list[AlphaCandidate],
        cluster_state: ClusterState | None,
        market_regime: str | None = None,
    ) -> tuple[AlphaCandidate, AlphaCandidate]:
        parent_a = self._weighted_parent_choice(ordered, cluster_state, market_regime=market_regime)
        alternatives = [
            candidate
            for candidate in ordered
            if candidate.expression != parent_a.expression
            and (
                candidate.metrics is None
                or parent_a.metrics is None
                or candidate.metrics.concept_tag != parent_a.metrics.concept_tag
                or candidate.metrics.cluster_id != parent_a.metrics.cluster_id
            )
        ]
        if not alternatives:
            alternatives = [candidate for candidate in ordered if candidate.expression != parent_a.expression]
        parent_b = self.rng.choice(alternatives or ordered[:2])
        return parent_a, parent_b

    def _parameter_mutation(
        self,
        payload: ExpressionNode,
        _: str,
        __: MetaLearningEngine | None,
        ___: str | None,
    ) -> ExpressionNode | None:
        candidates = [(path, node) for path, node in payload.walk() if isinstance(node, NumberNode)]
        if not candidates:
            return None
        path, node = self.rng.choice(candidates)
        replacement = NumberNode(self._tweak_lookback(int(node.value)))
        return clone_and_replace(payload, path, replacement)

    def _primitive_mutation(
        self,
        payload: ExpressionNode,
        source_concept: str,
        meta_learning: MetaLearningEngine | None,
        __: str | None,
    ) -> ExpressionNode | None:
        candidates = [(path, node) for path, node in payload.walk() if isinstance(node, VariableNode)]
        if not candidates:
            return None
        path, node = self.rng.choice(candidates)
        replacement = VariableNode(self._primitive(meta_learning, source_concept, exclude={node.name}, memory=self._memory_context))
        return clone_and_replace(payload, path, replacement)

    def _operator_mutation(
        self,
        payload: ExpressionNode,
        _: str,
        meta_learning: MetaLearningEngine | None,
        __: str | None,
    ) -> ExpressionNode | None:
        candidates = [(path, node) for path, node in payload.walk() if isinstance(node, CallNode) and node.name in ALLOWED_TIME_OPERATORS]
        if not candidates:
            return None
        path, node = self.rng.choice(candidates)
        replacement = node.clone()
        replacement.name = self._operator_swap(node.name, meta_learning, memory=self._memory_context)
        return clone_and_replace(payload, path, replacement)

    def _condition_toggle_mutation(
        self,
        payload: ExpressionNode,
        source_concept: str,
        meta_learning: MetaLearningEngine | None,
        regime_label: str | None,
    ) -> ExpressionNode | None:
        if isinstance(payload, IfElseNode):
            return payload.when_true.clone() if self.rng.random() < 0.5 else payload.when_false.clone()
        alternate = self._pattern_node(self._concept_shift(source_concept, regime_label), self._base_lookback(), meta_learning)
        return IfElseNode(
            condition=self._condition_node(),
            when_true=payload.clone(),
            when_false=alternate,
        )

    def _structure_refinement_mutation(
        self,
        payload: ExpressionNode,
        source_concept: str,
        meta_learning: MetaLearningEngine | None,
        regime_label: str | None,
    ) -> ExpressionNode | None:
        alternate = self._pattern_node(self._concept_shift(source_concept, regime_label), self._base_lookback(), meta_learning)
        joiner = "+" if self.rng.random() < 0.65 else "*"
        return BinaryNode(payload.clone(), joiner, alternate)

    def _normalization_mutation(
        self,
        payload: ExpressionNode,
        _: str,
        __: MetaLearningEngine | None,
        ___: str | None,
    ) -> ExpressionNode | None:
        lookback = self._base_lookback()
        denominator = CallNode("stddev", [payload.clone(), NumberNode(lookback)])
        return BinaryNode(payload.clone(), "/", denominator)

    def _sign_flip_mutation(
        self,
        payload: ExpressionNode,
        _: str,
        __: MetaLearningEngine | None,
        ___: str | None,
    ) -> ExpressionNode | None:
        if isinstance(payload, UnaryNode) and payload.op == "-":
            return payload.operand.clone()
        return UnaryNode("-", payload.clone())

    def _extract_payload(self, root: ExpressionNode) -> ExpressionNode:
        if not isinstance(root, CallNode) or root.name != "rank" or len(root.args) != 1:
            raise ValueError("Expected a rank-wrapped alpha expression.")
        return root.args[0].clone()

    def _pattern_node(
        self,
        concept: str,
        lookback: int,
        meta_learning: MetaLearningEngine | None = None,
    ) -> ExpressionNode:
        return self.parser.parse_fragment(self._pattern_string(concept, lookback, self._base_lookback(exclude={lookback}), meta_learning))

    def _pattern_string(
        self,
        concept: str,
        lookback: int,
        secondary_lookback: int,
        meta_learning: MetaLearningEngine | None,
    ) -> str:
        return self._structured_template_string(concept, lookback, secondary_lookback, meta_learning)

    def _primitive(
        self,
        meta_learning: MetaLearningEngine | None,
        target_concept: str | None,
        exclude: set[str] | None = None,
        memory: AlphaMemory | None = None,
    ) -> str:
        exclude = exclude or set()
        weighted: list[tuple[str, float]] = []
        for feature in ALLOWED_VARIABLES:
            if feature in exclude:
                continue
            weight = meta_learning.feature_weight(feature) if meta_learning is not None else 1.0
            if target_concept == "momentum" and feature in {"close", "returns", "vwap"}:
                weight += 0.8
            if target_concept == "reversal" and feature in {"close", "open", "vwap"}:
                weight += 0.8
            if target_concept == "volume" and feature in {"volume", "adv20"}:
                weight += 1.0
            if target_concept == "volatility" and feature in {"high", "low", "returns"}:
                weight += 0.9
            weighted.append((feature, max(0.10, weight)))
        return self._weighted_choice(weighted)

    def _condition_node(self) -> CompareNode:
        if self.rng.random() < 0.7:
            return CompareNode(VariableNode("volume"), ">", VariableNode("adv20"))
        return CompareNode(VariableNode("close"), ">", VariableNode("vwap"))

    def _operator_swap(self, operator: str, meta_learning: MetaLearningEngine | None, memory: AlphaMemory | None = None) -> str:
        swap_groups = {
            "ts_rank": ("ts_mean", "ts_min", "ts_max", "delta", "ts_delay", "stddev"),
            "ts_mean": ("ts_rank", "ts_min", "ts_max", "stddev"),
            "ts_min": ("ts_mean", "ts_max", "ts_rank"),
            "ts_max": ("ts_mean", "ts_min", "ts_rank"),
            "delta": ("ts_delay", "ts_rank", "ts_mean"),
            "ts_delay": ("delta", "ts_rank", "ts_mean"),
            "stddev": ("ts_mean", "ts_rank", "ts_max"),
            "correlation": ("covariance",),
            "covariance": ("correlation",),
        }
        options = list(swap_groups.get(operator, ()))
        if not options:
            return operator
        weighted = [
            (
                candidate,
                (meta_learning.operator_weight(candidate) if meta_learning is not None else 1.0)
                * (memory.operator_generation_weight(candidate) if memory is not None else 1.0),
            )
            for candidate in options
        ]
        return self._weighted_choice(weighted)

    def _sample_target_concept(
        self,
        selected: list[AlphaCandidate],
        meta_learning: MetaLearningEngine | None,
        exploration_ratio: float,
        regime_label: str | None = None,
        memory: AlphaMemory | None = None,
    ) -> str:
        counts = Counter(
            candidate.metrics.concept_tag
            for candidate in selected
            if candidate.metrics is not None
        )
        weighted: list[tuple[str, float]] = []
        for concept in ("momentum", "reversal", "volatility", "volume", "hybrid"):
            scarcity = 1.0 / (1.0 + counts.get(concept, 0))
            learned = meta_learning.concept_weight(concept) if meta_learning is not None else 1.0
            regime_bias = self._regime_concept_multiplier(concept, regime_label)
            failure_bias = memory.concept_generation_weight(concept) if memory is not None else 1.0
            weighted.append((concept, max(0.10, learned * scarcity * (1.0 + exploration_ratio) * regime_bias * failure_bias)))
        return self._weighted_choice(weighted)

    def _weighted_parent_choice(
        self,
        candidates: list[AlphaCandidate],
        cluster_state: ClusterState | None,
        market_regime: str | None = None,
    ) -> AlphaCandidate:
        weighted: list[tuple[AlphaCandidate, float]] = []
        for candidate in candidates:
            cluster_bonus = 1.0
            if cluster_state is not None and candidate.metrics is not None:
                if candidate.metrics.cluster_id in cluster_state.scarce_clusters:
                    cluster_bonus += 0.30
                if candidate.metrics.cluster_id in cluster_state.crowded_clusters:
                    cluster_bonus -= 0.15
            brain_fitness = candidate.metrics.brain_fitness if candidate.metrics is not None else 0.0
            sharpe = candidate.metrics.sharpe if candidate.metrics is not None else 0.0
            novelty = candidate.metrics.novelty_score if candidate.metrics is not None else 0.0
            regime_bonus = 1.0 + self._regime_parent_score(candidate, market_regime)
            weighted.append(
                (
                    candidate,
                    max(0.10, 1.0 + max(0.0, brain_fitness) + max(0.0, sharpe) + max(0.0, novelty)) * cluster_bonus * regime_bonus,
                )
            )
        return self._weighted_choice(weighted)

    def _regime_parent_score(self, candidate: AlphaCandidate, market_regime: str | None) -> float:
        if candidate.metrics is None:
            return 0.0
        regime_specific = 0.0
        if market_regime == "high_vol":
            regime_specific = candidate.metrics.high_vol_sharpe
        elif market_regime == "low_vol":
            regime_specific = candidate.metrics.low_vol_sharpe
        concept_bonus = self._regime_concept_multiplier(candidate.metrics.concept_tag, market_regime) - 1.0
        return max(0.0, regime_specific / 4.0) + max(0.0, concept_bonus)

    def _regime_concept_multiplier(self, concept: str, regime_label: str | None) -> float:
        if regime_label == "high_vol":
            if concept == "reversal":
                return 1.8
            if concept == "momentum":
                return 0.7
            if concept == "volatility":
                return 1.25
        if regime_label == "low_vol":
            if concept == "momentum":
                return 1.8
            if concept == "reversal":
                return 0.75
            if concept == "volatility":
                return 0.9
        return 1.0

    def _weighted_choice(self, weighted):
        total = sum(weight for _, weight in weighted)
        threshold = self.rng.random() * total
        running = 0.0
        for value, weight in weighted:
            running += weight
            if running >= threshold:
                return value
        return weighted[-1][0]

    def _base_lookback(self, exclude: set[int] | None = None) -> int:
        exclude = exclude or set()
        candidates = [lookback for lookback in LOOKBACKS if lookback not in exclude]
        pool = candidates or list(LOOKBACKS)
        weighted = []
        for lookback in pool:
            weight = 1.0
            if lookback in PREFERRED_LOOKBACKS:
                weight += 2.5
            elif lookback <= 10:
                weight *= 0.45
            weighted.append((lookback, weight))
        return self._weighted_choice(weighted)

    def _tweak_lookback(self, current: int) -> int:
        ordered = sorted(set(LOOKBACKS))
        if current not in ordered:
            ordered.append(current)
            ordered.sort()
        current_index = ordered.index(current)
        candidate_indexes = sorted(
            {
                max(0, current_index - 1),
                current_index,
                min(len(ordered) - 1, current_index + 1),
            }
        )
        weighted = []
        for candidate_index in candidate_indexes:
            lookback = ordered[candidate_index]
            weight = 1.0
            if lookback > current:
                weight += 1.5
            if lookback in PREFERRED_LOOKBACKS:
                weight += 1.5
            if lookback <= 10:
                weight *= 0.5
            weighted.append((lookback, weight))
        return self._weighted_choice(weighted)

    def _paired_concept(self, concept: str) -> str:
        pairs = {
            "momentum": "volume",
            "reversal": "volume",
            "volatility": "momentum",
            "volume": "reversal",
            "hybrid": "momentum",
        }
        return pairs.get(concept, "hybrid")

    def _concept_shift(self, concept: str, regime_label: str | None) -> str:
        if regime_label == "high_vol":
            if concept == "momentum":
                return "reversal"
            if concept == "volume":
                return "reversal"
            return "volatility"
        if regime_label == "low_vol":
            if concept in {"reversal", "volatility"}:
                return "momentum"
            return "momentum"
        if concept == "momentum":
            return "reversal"
        if concept == "reversal":
            return "volume"
        if concept == "volume":
            return "volatility"
        if concept == "volatility":
            return "hybrid"
        return self._paired_concept(concept)

    def _normalize_expression(self, expression: str) -> str | None:
        try:
            normalized = self.parser.to_brain_expression(expression)
            if len(normalized) > self.config.max_expression_length:
                return None
            parsed = self.parser.parse(normalized)
            if parsed.depth() > self.config.max_expression_depth:
                return None
            if self._operator_count(parsed) > self.config.max_operator_count:
                return None
            return normalized
        except Exception:
            return None

    def _accept_expression(self, expression: str, memory: AlphaMemory | None) -> bool:
        if memory is None:
            return True
        penalty = memory.expression_generation_penalty(expression)
        if penalty <= 0.0:
            return True
        acceptance_probability = max(0.10, 1.0 - penalty)
        return self.rng.random() <= acceptance_probability

    def _operator_count(self, root: ExpressionNode) -> int:
        count = 0
        for _, node in root.walk():
            if isinstance(node, (CallNode, BinaryNode, UnaryNode, CompareNode, IfElseNode)):
                count += 1
        return count

    def _sample_structured_template_expression(
        self,
        target_concept: str,
        meta_learning: MetaLearningEngine | None,
        memory: AlphaMemory | None = None,
    ) -> str | None:
        template_type = self._sample_template_type(target_concept, meta_learning, memory)
        lookback_n = self._base_lookback()
        lookback_m = self._base_lookback(exclude={lookback_n})
        payload = self._structured_template_string(template_type, lookback_n, lookback_m, meta_learning, memory)
        return self._normalize_expression(f"rank({payload})")

    def _fallback_expression_candidates(
        self,
        meta_learning: MetaLearningEngine | None,
        memory: AlphaMemory | None = None,
        target_concept: str | None = None,
    ) -> list[str]:
        concepts = [target_concept] if target_concept is not None else ["momentum", "reversal", "volume", "volatility", "hybrid"]
        candidates: list[str] = []
        seen: set[str] = set()
        for concept in concepts:
            for lookback_n in LOOKBACKS:
                for lookback_m in LOOKBACKS:
                    payload = self._structured_template_string(concept, lookback_n, lookback_m, meta_learning, memory=None)
                    normalized = self._normalize_expression(f"rank({payload})")
                    if normalized is None or normalized in seen:
                        continue
                    if memory is not None and not self._accept_expression(normalized, memory):
                        continue
                    seen.add(normalized)
                    candidates.append(normalized)
        return candidates

    def _sample_template_type(
        self,
        target_concept: str,
        meta_learning: MetaLearningEngine | None,
        memory: AlphaMemory | None = None,
    ) -> str:
        template_types = ("momentum", "reversal", "volume", "volatility", "hybrid")
        weighted: list[tuple[str, float]] = []
        for template_type in template_types:
            weight = 1.0
            if template_type == target_concept:
                weight += 2.0
            if meta_learning is not None:
                weight += max(0.0, meta_learning.concept_weight(template_type) - 1.0)
            if memory is not None:
                weight *= memory.template_generation_weight(template_type)
            weighted.append((template_type, weight))
        return self._weighted_choice(weighted)

    def _structured_template_string(
        self,
        template_type: str,
        lookback_n: int,
        lookback_m: int,
        meta_learning: MetaLearningEngine | None,
        memory: AlphaMemory | None = None,
    ) -> str:
        templates = {
            "momentum": [
                f"ts_rank((close - ts_delay(close, {lookback_n})), {lookback_m})",
                f"ts_rank((close - ts_delay(close, {lookback_m})), {lookback_n})",
            ],
            "reversal": [
                f"(-(close - ts_mean(close, {lookback_n})))",
                f"(-(close - ts_mean(close, {lookback_m})))",
            ],
            "volume": [
                f"((volume / ts_mean(volume, {lookback_n})) * returns)",
                f"((volume / ts_mean(volume, {lookback_m})) * returns)",
            ],
            "volatility": [
                f"stddev(returns, {lookback_n})",
                f"stddev(returns, {lookback_m})",
            ],
            "hybrid": [
                "((close - vwap) * (volume / adv20))",
            ],
        }
        choices = templates.get(template_type, templates["hybrid"])
        if meta_learning is not None or memory is not None:
            def _choice_score(expression: str) -> float:
                learned = meta_learning.expression_prior(f"rank({expression})") if meta_learning is not None else 0.0
                failure_penalty = memory.expression_generation_penalty(f"rank({expression})") if memory is not None else 0.0
                return float(learned - failure_penalty)

            choices = sorted(choices, key=_choice_score, reverse=True)
        return self.rng.choice(choices)
