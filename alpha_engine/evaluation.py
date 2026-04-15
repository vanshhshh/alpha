from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import logging
import os
import time

import numpy as np
import pandas as pd

from alpha_engine.backtest import backtest_signal
from alpha_engine.brain_simulator import simulate_brain
from alpha_engine.memory import AlphaMemory
from alpha_engine.parser import AlphaParseError, AlphaParser
from alpha_engine.regime_detection import build_regime_masks
from alpha_engine.utils import (
    REGIME_LABELS,
    AlphaCandidate,
    AlphaMetrics,
    EngineConfig,
    chunked,
    concept_distance,
    expression_token_set,
    infer_concept_tag,
    jaccard_distance,
    safe_corr,
)


LOGGER = logging.getLogger(__name__)


def _invalid_metrics(reason: str, concept_tag: str = "hybrid") -> AlphaMetrics:
    return AlphaMetrics(
        sharpe=-999.0,
        train_sharpe=-999.0,
        test_sharpe=-999.0,
        volatility=999.0,
        mean_return=-999.0,
        correlation_penalty=1.0,
        novelty_score=0.0,
        stability_score=0.0,
        regime_score=0.0,
        concept_diversity_bonus=0.0,
        failure_similarity_penalty=1.0,
        overfit_penalty=1.0,
        max_correlation=1.0,
        turnover=1.0,
        sub_universe_sharpe=-999.0,
        high_vol_sharpe=-999.0,
        low_vol_sharpe=-999.0,
        brain_fitness=-999.0,
        brain_passed=False,
        research_valid=False,
        near_miss_score=float("-inf"),
        brain_rejection_reason=reason,
        concept_tag=concept_tag,
        cluster_id=-1,
        cluster_density=1.0,
        best_regime="unassigned",
        fitness=float("-inf"),
        is_valid=False,
        rejection_reason=reason,
    )


def research_valid(metrics: AlphaMetrics) -> bool:
    return bool(
        metrics.is_valid
        and np.isfinite(metrics.sharpe)
        and metrics.sharpe > 0.0
        and 0.01 <= metrics.turnover <= 0.70
    )


def near_miss_score(metrics: AlphaMetrics) -> float:
    return float(
        (0.4 * metrics.sharpe)
        + (0.3 * metrics.test_sharpe)
        + (0.2 * metrics.sub_universe_sharpe)
        - (0.1 * metrics.correlation_penalty)
    )


def should_audit_candidate(expression: str, config: EngineConfig) -> bool:
    return bool(config.debug_alpha_expression and expression == config.debug_alpha_expression)


def failure_reason_for_candidate(candidate: AlphaCandidate) -> str:
    if candidate.metrics is None:
        return "missing_metrics"
    if candidate.metrics.brain_rejection_reason:
        return candidate.metrics.brain_rejection_reason
    if candidate.metrics.rejection_reason:
        return candidate.metrics.rejection_reason
    if candidate.metrics.brain_passed:
        return "passed"
    if candidate.metrics.research_valid:
        return "research_valid_only"
    return "unknown"


def print_failure_summary(candidates: list[AlphaCandidate]) -> None:
    reason_counts = Counter(failure_reason_for_candidate(candidate) for candidate in candidates)
    print("FAILURE SUMMARY:")
    print(dict(reason_counts))


def print_candidate_debug(candidate: AlphaCandidate, header: str = "=== BEST ALPHA DEBUG ===") -> None:
    metrics = candidate.metrics
    if metrics is None:
        return
    total_return = float(candidate.daily_returns.sum()) if candidate.daily_returns is not None else float("nan")
    print(header)
    print("Expression:", candidate.expression)
    print("Sharpe:", float(metrics.sharpe))
    print("Fitness:", float(metrics.brain_fitness))
    print("Turnover:", float(metrics.turnover))
    print("Return:", total_return)
    print("Train Sharpe:", float(metrics.train_sharpe))
    print("Test Sharpe:", float(metrics.test_sharpe))
    print("Sub-universe Sharpe:", float(metrics.sub_universe_sharpe))
    print("High-vol Sharpe:", float(metrics.high_vol_sharpe))
    print("Low-vol Sharpe:", float(metrics.low_vol_sharpe))
    print("Max correlation:", float(metrics.max_correlation))
    print("Brain passed:", bool(metrics.brain_passed))
    print("Research valid:", bool(metrics.research_valid))
    if metrics.overfit_penalty > 0.0:
        print("Overfit penalty applied")
    if metrics.failure_similarity_penalty > 0.0:
        print("Failure similarity penalty applied")
    if metrics.correlation_penalty > 0.0:
        print("Correlation penalty applied")


def compute_stability_score(daily_returns: pd.Series) -> float:
    clean = daily_returns.replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 80:
        return 0.0

    chunk_sharpes: list[float] = []
    boundaries = np.linspace(0, len(clean), num=5, dtype=int)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        chunk = clean.iloc[start:stop]
        if len(chunk) < 20:
            continue
        volatility = float(chunk.std(ddof=0))
        if volatility <= 1e-12:
            chunk_sharpes.append(0.0)
            continue
        sharpe = np.sqrt(252.0) * float(chunk.mean()) / volatility
        chunk_sharpes.append(float(sharpe))

    if len(chunk_sharpes) < 2:
        return 0.0

    positive_ratio = float(np.mean([score > 0 for score in chunk_sharpes]))
    dispersion = float(np.std(chunk_sharpes))
    smoothness = 1.0 / (1.0 + dispersion)
    worst_chunk_guard = 1.0 / (1.0 + max(0.0, -min(chunk_sharpes)))
    return float(np.clip((0.45 * positive_ratio) + (0.35 * smoothness) + (0.20 * worst_chunk_guard), 0.0, 1.0))


def compute_regime_profile(daily_returns: pd.Series, regime_masks: dict[str, pd.Series]) -> tuple[float, str, dict[str, float]]:
    clean = daily_returns.replace([np.inf, -np.inf], np.nan)
    regime_sharpes: dict[str, float] = {}
    for regime_name, mask in regime_masks.items():
        aligned_mask = mask.reindex(clean.index, fill_value=False)
        regime_returns = clean.loc[aligned_mask].dropna()
        if len(regime_returns) < 20:
            continue
        volatility = float(regime_returns.std(ddof=0))
        if volatility <= 1e-12:
            regime_sharpes[regime_name] = 0.0
            continue
        sharpe = np.sqrt(252.0) * float(regime_returns.mean()) / volatility
        regime_sharpes[regime_name] = float(sharpe)

    if not regime_sharpes:
        return 0.0, "unassigned", {"high_vol": 0.0, "low_vol": 0.0}

    complete_regime_sharpes = {regime: float(regime_sharpes.get(regime, 0.0)) for regime in REGIME_LABELS}
    regime_array = np.array(list(complete_regime_sharpes.values()), dtype=float)
    normalized_quality = float(np.mean((np.tanh(regime_array / 3.0) + 1.0) / 2.0))
    positive_breadth = float(np.mean(regime_array > 0))
    balance = 1.0 / (1.0 + float(np.std(regime_array)))
    worst_regime_guard = 1.0 / (1.0 + max(0.0, -float(regime_array.min())))
    coverage = min(1.0, len(regime_sharpes) / max(1, len(regime_masks)))
    score = float(
        np.clip(
            (0.25 * positive_breadth)
            + (0.20 * balance)
            + (0.25 * normalized_quality)
            + (0.20 * worst_regime_guard)
            + (0.10 * coverage),
            0.0,
            1.0,
        )
    )
    best_regime = max(complete_regime_sharpes.items(), key=lambda item: item[1])[0]
    return score, best_regime, complete_regime_sharpes


def build_return_frame(candidates: list[AlphaCandidate]) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for index, candidate in enumerate(candidates):
        if candidate.daily_returns is None:
            continue
        columns[f"cand_{index}"] = candidate.daily_returns
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns).fillna(0.0)


def compute_overfit_penalty(train_sharpe: float, test_sharpe: float, config: EngineConfig) -> float:
    if train_sharpe <= 0.0:
        return 0.0 if test_sharpe >= train_sharpe else min(1.0, abs(test_sharpe - train_sharpe) / 3.0)

    ratio = test_sharpe / max(1e-6, train_sharpe)
    gap = max(0.0, train_sharpe - test_sharpe)
    penalty = 0.0
    if ratio < config.overfit_ratio_floor:
        penalty += (config.overfit_ratio_floor - ratio) / max(config.overfit_ratio_floor, 1e-6)
    if gap > config.overfit_gap_threshold:
        penalty += (gap - config.overfit_gap_threshold) / max(config.overfit_gap_threshold, 1e-6)
    return float(min(1.5, penalty))


def _concept_pool_counts(
    candidates: list[AlphaCandidate],
    reference_candidates: list[AlphaCandidate],
    memory: AlphaMemory | None,
) -> Counter:
    counts: Counter = Counter()
    for candidate in candidates + reference_candidates:
        concept_tag = candidate.metrics.concept_tag if candidate.metrics is not None else infer_concept_tag(candidate.expression)
        counts[concept_tag] += 1
    if memory is not None:
        counts.update(memory.concept_counts())
    return counts


@dataclass(slots=True)
class BaseEvaluationResult:
    metrics: AlphaMetrics
    daily_returns: pd.Series | None
    expression_depth: int
    eval_seconds: float = 0.0


_WORKER_MARKET_DATA = None
_WORKER_CONFIG: EngineConfig | None = None
_WORKER_PARSER: AlphaParser | None = None
_WORKER_REGIME_MASKS: dict[str, pd.Series] | None = None


def _clone_base_result(result: BaseEvaluationResult) -> BaseEvaluationResult:
    return BaseEvaluationResult(
        metrics=replace(result.metrics),
        daily_returns=None if result.daily_returns is None else result.daily_returns.copy(deep=False),
        expression_depth=result.expression_depth,
        eval_seconds=result.eval_seconds,
    )


def _early_reject_signal(finite_signal: pd.DataFrame) -> str | None:
    values = finite_signal.to_numpy(dtype=np.float32, copy=False)
    if values.size == 0:
        return "empty_signal"

    nan_ratio = float(np.isnan(values).mean())
    if nan_ratio > 0.98:
        return "excessive_signal_nan"

    global_std = float(np.nanstd(values))
    if not np.isfinite(global_std) or global_std < 1e-8:
        return "near_constant_signal"

    cross_sectional_std = np.nanstd(values, axis=1)
    median_cross_std = float(np.nanmedian(cross_sectional_std)) if cross_sectional_std.size else 0.0
    if not np.isfinite(median_cross_std) or median_cross_std < 1e-8:
        return "cross_sectionally_constant_signal"
    return None


def _evaluate_expression_base(
    expression: str,
    market_data,
    parser: AlphaParser,
    config: EngineConfig,
    regime_masks: dict[str, pd.Series],
    audit: bool = False,
) -> BaseEvaluationResult:
    eval_started = time.perf_counter()
    concept_tag = infer_concept_tag(expression)
    try:
        parsed_expression = parser.parse(expression)
        expression_depth = max(0, parsed_expression.depth() - 1)
    except (AlphaParseError, KeyError, ValueError, TypeError, ZeroDivisionError):
        return BaseEvaluationResult(
            metrics=_invalid_metrics("parse_or_eval_failure", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=0,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    try:
        signal = parser.evaluate(parsed_expression, market_data)
    except (AlphaParseError, KeyError, ValueError, TypeError, ZeroDivisionError):
        return BaseEvaluationResult(
            metrics=_invalid_metrics("parse_or_eval_failure", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    coverage = float(signal.notna().mean().mean())
    if coverage < 0.75:
        return BaseEvaluationResult(
            metrics=_invalid_metrics("insufficient_signal_coverage", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    finite_signal = signal.replace([np.inf, -np.inf], np.nan)
    if finite_signal.isna().all().all():
        return BaseEvaluationResult(
            metrics=_invalid_metrics("all_nan_signal", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    early_rejection = _early_reject_signal(finite_signal)
    if early_rejection is not None:
        return BaseEvaluationResult(
            metrics=_invalid_metrics(early_rejection, concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    (
        daily_returns,
        sharpe,
        volatility,
        mean_return,
        train_sharpe,
        test_sharpe,
        prepared_signal,
        has_invalid_signal,
    ) = backtest_signal(
        finite_signal,
        market_data,
        config,
        train_fraction=config.train_fraction,
        audit=audit,
        expression_label=expression,
    )
    if has_invalid_signal:
        return BaseEvaluationResult(
            metrics=_invalid_metrics("signal_contains_nan", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )
    if not np.isfinite(sharpe) or not np.isfinite(volatility):
        return BaseEvaluationResult(
            metrics=_invalid_metrics("invalid_backtest_metrics", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )
    if float(daily_returns.abs().sum()) <= 1e-8:
        return BaseEvaluationResult(
            metrics=_invalid_metrics("dead_signal", concept_tag=concept_tag),
            daily_returns=None,
            expression_depth=expression_depth,
            eval_seconds=float(time.perf_counter() - eval_started),
        )

    stability_score = compute_stability_score(daily_returns)
    regime_score, best_regime, regime_sharpes = compute_regime_profile(daily_returns, regime_masks)
    overfit_penalty = compute_overfit_penalty(train_sharpe, test_sharpe, config)
    brain_metrics = simulate_brain(
        signal=finite_signal,
        market_data=market_data,
        config=config,
        train_sharpe=float(train_sharpe),
        test_sharpe=float(test_sharpe),
        stability_score=stability_score,
        regime_score=regime_score,
        max_corr=0.0,
        expression_depth=expression_depth,
        prepared_signal=prepared_signal,
        portfolio_returns=daily_returns,
        mean_return=float(daily_returns.mean()),
        audit=audit,
        expression_label=expression,
    )

    metrics = AlphaMetrics(
        sharpe=float(brain_metrics.sharpe),
        train_sharpe=float(train_sharpe),
        test_sharpe=float(test_sharpe),
        volatility=float(volatility),
        mean_return=float(mean_return),
        correlation_penalty=0.0,
        novelty_score=0.0,
        stability_score=stability_score,
        regime_score=regime_score,
        concept_diversity_bonus=0.0,
        failure_similarity_penalty=0.0,
        overfit_penalty=overfit_penalty,
        max_correlation=0.0,
        turnover=float(brain_metrics.turnover),
        sub_universe_sharpe=float(brain_metrics.sub_universe_sharpe),
        high_vol_sharpe=float(regime_sharpes.get("high_vol", 0.0)),
        low_vol_sharpe=float(regime_sharpes.get("low_vol", 0.0)),
        brain_fitness=float(brain_metrics.fitness),
        brain_passed=bool(brain_metrics.passed),
        research_valid=False,
        near_miss_score=float("-inf"),
        brain_rejection_reason=brain_metrics.rejection_reason,
        concept_tag=concept_tag,
        cluster_id=-1,
        cluster_density=1.0,
        best_regime=best_regime,
        fitness=float(brain_metrics.fitness),
        is_valid=True,
        rejection_reason=None,
    )

    if brain_metrics.rejection_reason in {"signal_contains_nan", "pnl_contains_nan"}:
        metrics = replace(
            metrics,
            is_valid=False,
            rejection_reason=brain_metrics.rejection_reason,
            brain_rejection_reason=brain_metrics.rejection_reason,
        )
    elif brain_metrics.turnover < config.brain_min_turnover or brain_metrics.turnover > config.brain_max_turnover:
        metrics = replace(
            metrics,
            is_valid=False,
            rejection_reason=brain_metrics.rejection_reason,
            brain_rejection_reason=brain_metrics.rejection_reason,
        )

    return BaseEvaluationResult(
        metrics=metrics,
        daily_returns=daily_returns.astype(np.float32, copy=False),
        expression_depth=expression_depth,
        eval_seconds=float(time.perf_counter() - eval_started),
    )


def _initialize_evaluation_worker(
    config: EngineConfig,
    market_data,
    regime_masks: dict[str, pd.Series],
) -> None:
    global _WORKER_CONFIG, _WORKER_MARKET_DATA, _WORKER_PARSER, _WORKER_REGIME_MASKS
    _WORKER_CONFIG = config
    _WORKER_MARKET_DATA = market_data
    _WORKER_PARSER = AlphaParser(config)
    _WORKER_REGIME_MASKS = regime_masks


def _evaluate_expression_worker(expression: str) -> tuple[str, BaseEvaluationResult]:
    assert _WORKER_CONFIG is not None
    assert _WORKER_MARKET_DATA is not None
    assert _WORKER_PARSER is not None
    assert _WORKER_REGIME_MASKS is not None
    return (
        expression,
        _evaluate_expression_base(
            expression,
            _WORKER_MARKET_DATA,
            _WORKER_PARSER,
            _WORKER_CONFIG,
            _WORKER_REGIME_MASKS,
            audit=False,
        ),
    )


def _resolve_evaluation_workers(config: EngineConfig, market_data, pending_count: int) -> int:
    if pending_count < config.parallel_min_candidates:
        return 1
    if config.evaluation_workers > 0:
        return max(1, config.evaluation_workers)
    cpu_total = os.cpu_count() or 1
    auto_workers = min(8, max(1, cpu_total - 1))
    if len(market_data.tickers) >= 2500:
        auto_workers = min(auto_workers, 4)
    return max(1, auto_workers)


def evaluate_population(
    candidates: list[AlphaCandidate],
    market_data,
    parser: AlphaParser,
    config: EngineConfig,
    reference_candidates: list[AlphaCandidate] | None = None,
    memory: AlphaMemory | None = None,
    scorer=None,
) -> list[AlphaCandidate]:
    reference_candidates = reference_candidates or []
    regime_masks = build_regime_masks(market_data, config.regime_lookback)

    evaluated: list[AlphaCandidate] = []
    candidate_groups: dict[str, list[AlphaCandidate]] = {}
    predicted_scores: dict[str, float] = {}
    expression_results: dict[str, BaseEvaluationResult] = {}
    pending_expressions: list[str] = []

    for batch in chunked(candidates, config.batch_size):
        for candidate in batch:
            candidate_groups.setdefault(candidate.expression, []).append(candidate)

    for expression in candidate_groups:
        concept_tag = infer_concept_tag(expression)
        audit_candidate = should_audit_candidate(expression, config)
        try:
            parsed_expression = parser.parse(expression)
            expression_depth = max(0, parsed_expression.depth() - 1)
        except (AlphaParseError, KeyError, ValueError, TypeError, ZeroDivisionError):
            expression_results[expression] = BaseEvaluationResult(
                metrics=_invalid_metrics("parse_or_eval_failure", concept_tag=concept_tag),
                daily_returns=None,
                expression_depth=0,
            )
            continue

        if scorer is not None and getattr(scorer, "is_ready", False) and not audit_candidate:
            should_skip, predicted_score = scorer.should_skip(expression, parsed_expression=parsed_expression)
            if predicted_score is not None:
                predicted_scores[expression] = float(predicted_score)
            if should_skip:
                expression_results[expression] = BaseEvaluationResult(
                    metrics=_invalid_metrics("ml_score_filter", concept_tag=concept_tag),
                    daily_returns=None,
                    expression_depth=expression_depth,
                )
                continue

        cached_result = parser.get_cached_evaluation(expression)
        if cached_result is not None:
            expression_results[expression] = _clone_base_result(cached_result)
            continue
        pending_expressions.append(expression)

    audited_pending = [expression for expression in pending_expressions if should_audit_candidate(expression, config)]
    audited_pending_set = set(audited_pending)
    regular_pending = [expression for expression in pending_expressions if expression not in audited_pending_set]

    for expression in audited_pending:
        result = _evaluate_expression_base(expression, market_data, parser, config, regime_masks, audit=True)
        expression_results[expression] = result
        parser.set_cached_evaluation(expression, _clone_base_result(result))

    worker_count = _resolve_evaluation_workers(config, market_data, len(regular_pending))
    expression_timings: dict[str, float] = {}

    if worker_count <= 1:
        for expression in regular_pending:
            result = _evaluate_expression_base(expression, market_data, parser, config, regime_masks, audit=False)
            expression_results[expression] = result
            expression_timings[expression] = result.eval_seconds
            parser.set_cached_evaluation(expression, _clone_base_result(result))
    else:
        chunksize = max(1, len(regular_pending) // max(1, worker_count * 4))
        try:
            with ProcessPoolExecutor(
                max_workers=worker_count,
                initializer=_initialize_evaluation_worker,
                initargs=(config, market_data, regime_masks),
            ) as executor:
                for expression, result in executor.map(_evaluate_expression_worker, regular_pending, chunksize=chunksize):
                    expression_results[expression] = result
                    expression_timings[expression] = result.eval_seconds
                    parser.set_cached_evaluation(expression, _clone_base_result(result))
        except Exception:
            for expression in regular_pending:
                result = _evaluate_expression_base(expression, market_data, parser, config, regime_masks, audit=False)
                expression_results[expression] = result
                expression_timings[expression] = result.eval_seconds
                parser.set_cached_evaluation(expression, _clone_base_result(result))

    if expression_timings:
        total_eval_seconds = float(sum(expression_timings.values()))
        slowest = sorted(expression_timings.items(), key=lambda item: item[1], reverse=True)[:5]
        LOGGER.info(
            "Population evaluation timings | expressions=%s | total_eval_cpu_s=%.3f | avg_eval_s=%.3f | slowest=%s",
            len(expression_timings),
            total_eval_seconds,
            total_eval_seconds / max(1, len(expression_timings)),
            ", ".join(f"{name}:{seconds:.3f}s" for name, seconds in slowest),
        )

    for candidate in candidates:
        base_result = expression_results.get(candidate.expression)
        if base_result is None:
            candidate.metrics = _invalid_metrics("missing_evaluation_result", concept_tag=infer_concept_tag(candidate.expression))
            candidate.daily_returns = None
            evaluated.append(candidate)
            continue
        cloned_result = _clone_base_result(base_result)
        failure_similarity_penalty = (
            memory.failure_similarity_penalty(candidate.expression, cloned_result.metrics.concept_tag)
            if memory is not None and cloned_result.metrics.is_valid
            else 0.0
        )
        candidate.metrics = replace(
            cloned_result.metrics,
            failure_similarity_penalty=failure_similarity_penalty,
        )
        candidate.daily_returns = cloned_result.daily_returns
        if candidate.expression in predicted_scores:
            candidate.metadata["predicted_fitness"] = predicted_scores[candidate.expression]
        evaluated.append(candidate)

    valid_current = [candidate for candidate in evaluated if candidate.metrics and candidate.metrics.is_valid]
    if not valid_current:
        return evaluated

    current_frame = build_return_frame(valid_current)
    reference_frame = build_return_frame(reference_candidates)
    combined_frame = (
        pd.concat([current_frame, reference_frame.add_prefix("ref_")], axis=1)
        if not reference_frame.empty
        else current_frame
    ).fillna(0.0)
    corr_matrix = combined_frame.corr().abs().fillna(0.0)
    reference_labels = [column for column in corr_matrix.columns if column.startswith("ref_")]

    structural_pool = [
        (candidate.expression, expression_token_set(candidate.expression))
        for candidate in valid_current + reference_candidates
    ]
    concept_counts = _concept_pool_counts(valid_current, reference_candidates, memory)

    for index, candidate in enumerate(valid_current):
        assert candidate.metrics is not None
        audit_candidate = should_audit_candidate(candidate.expression, config)
        label = f"cand_{index}"
        correlations = corr_matrix[label].drop(labels=[label], errors="ignore")
        peer_correlations = correlations.drop(labels=reference_labels, errors="ignore")
        reference_correlations = correlations[reference_labels] if reference_labels else pd.Series(dtype=float)
        if correlations.empty:
            max_corr = 0.0
            peer_max_corr = 0.0
            mean_top_corr = 0.0
            correlation_penalty = 0.0
        else:
            correlation_array = correlations.to_numpy(dtype=float)
            reference_max_corr = float(reference_correlations.max()) if not reference_correlations.empty else 0.0
            peer_max_corr = float(peer_correlations.max()) if not peer_correlations.empty else 0.0
            max_corr = max(reference_max_corr, peer_max_corr)
            mean_top_corr = float(peer_correlations.nlargest(min(3, len(peer_correlations))).mean()) if not peer_correlations.empty else 0.0
            threshold_excess = np.clip(correlation_array - config.correlation_threshold, 0.0, None)
            crowding = float(correlations.nlargest(min(5, len(correlations))).mean())
            correlation_penalty = (0.60 * float(threshold_excess.mean())) + (0.40 * float(correlation_array.max()))
            correlation_penalty += 0.20 * crowding
            if np.any(threshold_excess > 0.0):
                correlation_penalty += 0.80 * float(max(0.0, peer_max_corr - config.correlation_threshold) ** 2)

        candidate_tokens = expression_token_set(candidate.expression)
        structural_distances = [
            jaccard_distance(candidate_tokens, pool_tokens)
            for pool_expression, pool_tokens in structural_pool
            if pool_expression != candidate.expression
        ]
        structural_distance = (
            float(np.mean(sorted(structural_distances)[: min(3, len(structural_distances))]))
            if structural_distances
            else 1.0
        )

        concept_tag = candidate.metrics.concept_tag
        concept_count = concept_counts.get(concept_tag, 0)
        rarity = 1.0 / (1.0 + concept_count)
        concept_memory_bonus = memory.concept_memory_bonus(concept_tag) if memory is not None else 0.5
        concept_distances = [
            concept_distance(
                concept_tag,
                other.metrics.concept_tag if other.metrics is not None else infer_concept_tag(other.expression),
            )
            for other in valid_current + reference_candidates
            if other.expression != candidate.expression
        ]
        concept_novelty = float(np.mean(concept_distances)) if concept_distances else 1.0
        concept_diversity_bonus = float(np.clip((0.65 * rarity) + (0.35 * concept_memory_bonus), 0.0, 1.0))

        novelty_score = float(
            np.clip(
                (0.35 * (1.0 - peer_max_corr))
                + (0.25 * (1.0 - mean_top_corr))
                + (0.25 * structural_distance)
                + (0.15 * concept_novelty),
                0.0,
                1.0,
            )
        )

        candidate.metrics = replace(
            candidate.metrics,
            correlation_penalty=float(correlation_penalty),
            novelty_score=novelty_score,
            concept_diversity_bonus=concept_diversity_bonus,
            max_correlation=max_corr,
            fitness=float(candidate.metrics.brain_fitness),
        )

        brain_rejection_reason = None
        final_brain_passed = bool(candidate.metrics.brain_passed)
        if not candidate.metrics.brain_passed:
            brain_rejection_reason = candidate.metrics.brain_rejection_reason
        elif candidate.metrics.test_sharpe < config.min_test_sharpe:
            brain_rejection_reason = "weak_test_sharpe"
        elif candidate.metrics.failure_similarity_penalty > 1.10 and candidate.metrics.test_sharpe < 0.25:
            brain_rejection_reason = "failure_signature_repeat"
        elif (
            candidate.metrics.train_sharpe > 0.0
            and candidate.metrics.test_sharpe < (config.overfit_ratio_floor * candidate.metrics.train_sharpe)
            and (candidate.metrics.train_sharpe - candidate.metrics.test_sharpe) > config.overfit_gap_threshold
        ):
            brain_rejection_reason = "overfit_train_test_gap"
        elif max_corr > config.hard_correlation_cap and novelty_score < 0.45:
            brain_rejection_reason = "excessive_crowding"
        elif max_corr > config.hard_correlation_cap:
            brain_rejection_reason = "brain_correlation_fail"

        if brain_rejection_reason is not None:
            final_brain_passed = False

        candidate.metrics = replace(
            candidate.metrics,
            research_valid=research_valid(candidate.metrics),
            near_miss_score=near_miss_score(candidate.metrics),
            brain_passed=final_brain_passed,
            brain_rejection_reason=brain_rejection_reason,
            rejection_reason=brain_rejection_reason or candidate.metrics.rejection_reason,
        )
        if audit_candidate:
            print_candidate_debug(candidate, header="=== DEBUG ALPHA ===")

    return evaluated


def correlation_matrix(candidates: list[AlphaCandidate]) -> pd.DataFrame:
    valid = [candidate for candidate in candidates if candidate.daily_returns is not None]
    return build_return_frame(valid).corr().abs().fillna(0.0)


def select_diverse_candidates(
    candidates: list[AlphaCandidate],
    target_count: int,
    config: EngineConfig,
) -> list[AlphaCandidate]:
    remaining = [
        candidate
        for candidate in candidates
        if candidate.metrics is not None and candidate.metrics.is_valid and candidate.daily_returns is not None
    ]
    remaining.sort(key=lambda candidate: candidate.fitness, reverse=True)

    selected: list[AlphaCandidate] = []
    soft_limit_count = max(1, target_count // 3)

    while remaining and len(selected) < target_count:
        best_index: int | None = None
        best_score = float("-inf")

        feasible_concepts = {
            candidate.metrics.concept_tag
            for candidate in remaining
            if candidate.metrics is not None
        }
        selected_concepts = Counter(
            candidate.metrics.concept_tag
            for candidate in selected
            if candidate.metrics is not None
        )

        for index, candidate in enumerate(remaining):
            assert candidate.metrics is not None
            correlations = [
                abs(safe_corr(candidate.daily_returns, incumbent.daily_returns))
                for incumbent in selected
                if incumbent.daily_returns is not None and candidate.daily_returns is not None
            ]
            max_corr = max(correlations, default=0.0)
            mean_corr = float(np.mean(correlations)) if correlations else 0.0
            same_concept_count = selected_concepts.get(candidate.metrics.concept_tag, 0)
            concept_mean_distance = (
                float(
                    np.mean(
                        [
                            concept_distance(candidate.metrics.concept_tag, incumbent.metrics.concept_tag)
                            for incumbent in selected
                            if incumbent.metrics is not None
                        ]
                    )
                )
                if selected
                else 1.0
            )
            cluster_scarcity_bonus = 1.0 - candidate.metrics.cluster_density
            novelty_bonus = candidate.metrics.novelty_score

            if max_corr > config.hard_correlation_cap:
                continue
            if (
                selected
                and len(selected) >= soft_limit_count
                and max_corr > config.correlation_threshold
                and novelty_bonus < config.novelty_soft_corr_bypass
            ):
                continue
            if (
                same_concept_count > 0
                and len(feasible_concepts - set(selected_concepts.keys())) > 0
                and concept_mean_distance < 1.0
            ):
                continue

            adjusted_score = (
                candidate.fitness
                - (config.diversity_selection_penalty * max_corr)
                - (0.35 * max(0.0, mean_corr - config.correlation_threshold))
                + (config.novelty_selection_bonus * novelty_bonus)
                + (config.concept_selection_bonus * concept_mean_distance)
                + (0.20 * cluster_scarcity_bonus)
                + (0.15 / (1.0 + same_concept_count))
            )
            if adjusted_score > best_score:
                best_score = adjusted_score
                best_index = index

        if best_index is None:
            break
        selected.append(remaining.pop(best_index))

    if len(selected) >= target_count:
        return selected

    for candidate in remaining:
        if candidate.daily_returns is None or candidate.metrics is None:
            continue
        correlations = [
            abs(safe_corr(candidate.daily_returns, incumbent.daily_returns))
            for incumbent in selected
            if incumbent.daily_returns is not None
        ]
        if max(correlations, default=0.0) <= config.hard_correlation_cap:
            selected.append(candidate)
        if len(selected) >= target_count:
            break
    return selected


def build_research_pool(candidates: list[AlphaCandidate], config: EngineConfig) -> list[AlphaCandidate]:
    eligible = [
        candidate
        for candidate in candidates
        if candidate.metrics is not None
        and candidate.metrics.is_valid
        and candidate.daily_returns is not None
        and candidate.metrics.research_valid
    ]
    if not eligible:
        fallback = [
            candidate
            for candidate in candidates
            if candidate.metrics is not None and candidate.metrics.is_valid and candidate.daily_returns is not None
        ]
        fallback.sort(
            key=lambda candidate: (
                candidate.metrics.sharpe,
                candidate.metrics.novelty_score,
                candidate.metrics.test_sharpe,
                candidate.metrics.near_miss_score,
            ),
            reverse=True,
        )
        return fallback[:10]

    ordered = sorted(
        eligible,
        key=lambda candidate: (
            candidate.metrics.near_miss_score,
            candidate.metrics.novelty_score,
            candidate.metrics.test_sharpe,
            candidate.fitness,
        ),
        reverse=True,
    )
    target_count = max(10, int(len(candidates) * config.survivor_fraction))
    return select_diverse_candidates(ordered, target_count, config)


def build_brain_ready(candidates: list[AlphaCandidate], config: EngineConfig) -> list[AlphaCandidate]:
    strict = [
        candidate
        for candidate in candidates
        if candidate.metrics is not None
        and candidate.metrics.is_valid
        and candidate.daily_returns is not None
        and candidate.metrics.brain_passed
        and candidate.metrics.max_correlation <= config.hard_correlation_cap
        and candidate.metrics.best_regime in REGIME_LABELS
    ]
    if not strict:
        return []
    return select_diverse_candidates(strict, max(config.elite_count, len(strict)), config)


def filter_candidates(candidates: list[AlphaCandidate], config: EngineConfig) -> list[AlphaCandidate]:
    return build_brain_ready(candidates, config)
