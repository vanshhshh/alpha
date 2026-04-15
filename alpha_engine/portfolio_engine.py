from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from alpha_engine.backtest import backtest_signal
from alpha_engine.brain_simulator import compute_forward_returns, cross_sectional_rank, normalize_signal, simulate_brain
from alpha_engine.correlation import compute_correlation_matrix
from alpha_engine.evaluation import (
    build_regime_masks,
    compute_regime_profile,
    compute_stability_score,
    near_miss_score,
    research_valid,
)
from alpha_engine.utils import AlphaCandidate, AlphaMetrics, EngineConfig, safe_corr


def _top_research_candidates(research_pool: list[AlphaCandidate], config: EngineConfig) -> list[AlphaCandidate]:
    target_count = min(config.portfolio_top_n_max, max(config.portfolio_top_n_min, len(research_pool)))
    ordered = sorted(
        research_pool,
        key=lambda candidate: (
            candidate.metrics.near_miss_score if candidate.metrics is not None else float("-inf"),
            candidate.metrics.test_sharpe if candidate.metrics is not None else float("-inf"),
            candidate.fitness,
        ),
        reverse=True,
    )
    return ordered[:target_count]


def _drop_highly_correlated(candidates: list[AlphaCandidate], threshold: float = 0.7) -> list[AlphaCandidate]:
    selected: list[AlphaCandidate] = []
    for candidate in candidates:
        keep = True
        for incumbent in list(selected):
            if candidate.daily_returns is None or incumbent.daily_returns is None:
                continue
            if abs(safe_corr(candidate.daily_returns, incumbent.daily_returns)) > threshold:
                incumbent_score = incumbent.metrics.near_miss_score if incumbent.metrics is not None else float("-inf")
                candidate_score = candidate.metrics.near_miss_score if candidate.metrics is not None else float("-inf")
                if candidate_score > incumbent_score:
                    selected.remove(incumbent)
                    break
                keep = False
                break
        if keep:
            selected.append(candidate)
    return selected


def _portfolio_member_signal(raw_signal: pd.DataFrame) -> pd.DataFrame:
    # Center the rank so the combined portfolio does not collapse into a long-only signal.
    ranked = cross_sectional_rank(raw_signal).sub(0.5)
    normalized = normalize_signal(ranked)
    return normalized.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32, copy=False)


def _evaluate_member_signals(
    candidates: list[AlphaCandidate],
    market_data,
    parser,
) -> tuple[list[AlphaCandidate], dict[str, pd.DataFrame]]:
    usable: list[AlphaCandidate] = []
    signal_cache: dict[str, pd.DataFrame] = {}
    for candidate in candidates:
        try:
            raw_signal = parser.evaluate(candidate.expression, market_data)
        except Exception:
            continue
        processed_signal = _portfolio_member_signal(raw_signal)
        if processed_signal.empty:
            continue
        usable.append(candidate)
        signal_cache[candidate.expression] = processed_signal
    return usable, signal_cache


def _equal_weights(candidates: list[AlphaCandidate]) -> dict[str, float]:
    if not candidates:
        return {}
    weight = 1.0 / float(len(candidates))
    return {candidate.expression: weight for candidate in candidates}


def _regression_weights(
    candidates: list[AlphaCandidate],
    signal_cache: dict[str, pd.DataFrame],
    market_data,
    config: EngineConfig,
) -> dict[str, float] | None:
    if not candidates:
        return None

    expressions = [candidate.expression for candidate in candidates if candidate.expression in signal_cache]
    if len(expressions) < 2:
        return _equal_weights([candidate for candidate in candidates if candidate.expression in signal_cache])

    forward_returns = compute_forward_returns(market_data.close, delay=config.brain_delay)
    split_index = max(1, min(len(forward_returns.index) - 1, int(len(forward_returns.index) * config.train_fraction)))
    train_index = forward_returns.index[:split_index]

    feature_count = len(expressions)
    xtx = np.eye(feature_count, dtype=np.float64) * float(config.portfolio_regression_ridge)
    xty = np.zeros(feature_count, dtype=np.float64)
    observation_count = 0

    for date in train_index:
        try:
            x_day = np.column_stack(
                [signal_cache[expression].loc[date].to_numpy(dtype=np.float64, copy=False) for expression in expressions]
            )
        except KeyError:
            continue
        y_day = forward_returns.loc[date].to_numpy(dtype=np.float64, copy=False)
        valid_mask = np.isfinite(y_day) & np.isfinite(x_day).all(axis=1)
        if not valid_mask.any():
            continue
        x_valid = x_day[valid_mask]
        y_valid = y_day[valid_mask]
        xtx += x_valid.T @ x_valid
        xty += x_valid.T @ y_valid
        observation_count += int(valid_mask.sum())

    if observation_count <= feature_count:
        return None

    try:
        raw_weights = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        raw_weights = np.linalg.pinv(xtx) @ xty

    raw_weights = np.clip(raw_weights, -5.0, 5.0)
    gross = float(np.abs(raw_weights).sum())
    if not np.isfinite(gross) or gross <= 1e-12:
        return None
    normalized_weights = raw_weights / gross
    return {
        expression: float(weight)
        for expression, weight in zip(expressions, normalized_weights, strict=False)
    }


def _assign_weights(
    candidates: list[AlphaCandidate],
    signal_cache: dict[str, pd.DataFrame],
    market_data,
    config: EngineConfig,
) -> tuple[dict[str, float], str]:
    if config.portfolio_weighting == "regression":
        weights = _regression_weights(candidates, signal_cache, market_data, config)
        if weights:
            return weights, "regression"
    return _equal_weights(candidates), "equal"


def _combine_signals(
    candidates: list[AlphaCandidate],
    weights: dict[str, float],
    signal_cache: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    combined: pd.DataFrame | None = None
    for candidate in candidates:
        signal = signal_cache.get(candidate.expression)
        if signal is None:
            continue
        weighted_signal = signal * float(weights.get(candidate.expression, 0.0))
        combined = weighted_signal if combined is None else combined.add(weighted_signal, fill_value=0.0)
    if combined is None:
        raise ValueError("Unable to build a mega-alpha from an empty candidate set.")
    return combined.astype(np.float32, copy=False)


def _post_process_mega_signal(signal: pd.DataFrame) -> pd.DataFrame:
    ranked = cross_sectional_rank(signal).sub(0.5)
    normalized = normalize_signal(ranked)
    return normalized.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32, copy=False)


def build_mega_alpha(
    research_pool: list[AlphaCandidate],
    market_data,
    parser,
    config: EngineConfig,
    comparison_pool: list[AlphaCandidate] | None = None,
) -> AlphaCandidate | None:
    if len(research_pool) < 2:
        return None

    seeded = _top_research_candidates(research_pool, config)
    diversified = _drop_highly_correlated(seeded, threshold=config.hard_correlation_cap)
    if len(diversified) < 2:
        return None

    diversified, signal_cache = _evaluate_member_signals(diversified, market_data, parser)
    if len(diversified) < 2:
        return None

    weights, weighting_method = _assign_weights(diversified, signal_cache, market_data, config)
    mega_signal = _post_process_mega_signal(_combine_signals(diversified, weights, signal_cache))
    (
        mega_returns,
        _raw_sharpe,
        volatility,
        mean_return,
        train_sharpe,
        test_sharpe,
        _prepared_signal,
        has_invalid_signal,
    ) = backtest_signal(mega_signal, market_data, config, train_fraction=config.train_fraction)
    if has_invalid_signal:
        return None

    stability_score = compute_stability_score(mega_returns)
    regime_score, best_regime, regime_sharpes = compute_regime_profile(
        mega_returns,
        build_regime_masks(market_data, config.regime_lookback),
    )
    comparison_pool = comparison_pool or []
    max_corr = max(
        [
            abs(safe_corr(mega_returns, other.daily_returns))
            for other in comparison_pool
            if other.daily_returns is not None
        ],
        default=0.0,
    )

    ensemble_corr = compute_correlation_matrix(diversified)
    if ensemble_corr.empty:
        correlation_penalty = 0.0
    else:
        upper_triangle = ensemble_corr.where(np.triu(np.ones(ensemble_corr.shape), k=1).astype(bool))
        correlation_penalty = float(upper_triangle.stack().mean()) if not upper_triangle.stack().empty else 0.0

    brain_metrics = simulate_brain(
        signal=mega_signal,
        market_data=market_data,
        config=config,
        train_sharpe=train_sharpe,
        test_sharpe=test_sharpe,
        stability_score=stability_score,
        regime_score=regime_score,
        max_corr=max_corr,
        expression_depth=4,
    )

    metrics = AlphaMetrics(
        sharpe=brain_metrics.sharpe,
        train_sharpe=float(train_sharpe),
        test_sharpe=float(test_sharpe),
        volatility=float(volatility),
        mean_return=float(mean_return),
        correlation_penalty=float(correlation_penalty),
        novelty_score=1.0,
        stability_score=float(stability_score),
        regime_score=float(regime_score),
        concept_diversity_bonus=1.0,
        failure_similarity_penalty=0.0,
        overfit_penalty=0.0,
        max_correlation=float(max_corr),
        turnover=float(brain_metrics.turnover),
        sub_universe_sharpe=float(brain_metrics.sub_universe_sharpe),
        high_vol_sharpe=float(regime_sharpes.get("high_vol", 0.0)),
        low_vol_sharpe=float(regime_sharpes.get("low_vol", 0.0)),
        brain_fitness=float(brain_metrics.fitness),
        brain_passed=bool(brain_metrics.passed),
        research_valid=False,
        near_miss_score=0.0,
        brain_rejection_reason=brain_metrics.rejection_reason,
        concept_tag="hybrid",
        cluster_id=-1,
        cluster_density=0.0,
        best_regime=best_regime,
        fitness=float(brain_metrics.fitness),
        is_valid=True,
        rejection_reason=None,
    )
    metrics = replace(
        metrics,
        research_valid=research_valid(metrics),
        near_miss_score=near_miss_score(metrics),
    )

    member_chunks = [
        f"{weights.get(candidate.expression, 0.0):.3f}*{candidate.expression}"
        for candidate in diversified[:6]
    ]
    suffix = " + ..." if len(diversified) > 6 else ""
    mega_expression = "MEGA_ALPHA[" + " | ".join(member_chunks) + suffix + "]"
    mega_candidate = AlphaCandidate(
        expression=mega_expression,
        origin="mega_alpha",
        metrics=metrics,
        daily_returns=mega_returns,
        metadata={
            "member_count": len(diversified),
            "weighting_method": weighting_method,
            "weights": "; ".join(member_chunks),
        },
    )
    if not mega_candidate.metrics.brain_passed:
        return None
    return mega_candidate
