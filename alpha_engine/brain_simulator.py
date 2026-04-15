from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from alpha_engine.utils import EngineConfig, MarketData, annualized_sharpe


@dataclass(slots=True)
class BrainSimulationMetrics:
    sharpe: float
    fitness: float
    turnover: float
    sub_universe_sharpe: float
    max_corr: float
    passed: bool
    rejection_reason: str | None = None


def cross_sectional_rank(df_signal: pd.DataFrame) -> pd.DataFrame:
    ranked = df_signal.rank(axis=1, pct=True, method="average")
    return ranked.replace([np.inf, -np.inf], np.nan)


def _preview_frame(frame: pd.DataFrame, row_count: int, column_count: int = 5) -> str:
    if frame.empty:
        return "<empty>"
    preview = frame.iloc[:row_count, : min(column_count, frame.shape[1])]
    return preview.to_string()


@lru_cache(maxsize=16)
def _cached_groups(tickers: tuple[str, ...], random_state: int, min_groups: int, max_groups: int) -> tuple[tuple[str, int], ...]:
    ticker_count = len(tickers)
    if ticker_count <= 0:
        return tuple()
    if ticker_count < min_groups:
        group_count = max(2, ticker_count // 2) if ticker_count >= 4 else 1
    else:
        density_groups = ticker_count // 200 if ticker_count >= 200 else min_groups
        group_count = min(max_groups, max(min_groups, density_groups))
    rng = np.random.default_rng(random_state)
    permutation = rng.permutation(ticker_count)
    assignments = {tickers[index]: int(slot % group_count) for slot, index in enumerate(permutation)}
    return tuple(sorted(assignments.items()))


def build_proxy_groups(market_data: MarketData, config: EngineConfig) -> dict[str, int]:
    cache_key = (
        "proxy_groups",
        tuple(market_data.tickers),
        config.random_state,
        config.proxy_group_count_min,
        config.proxy_group_count_max,
    )
    cached = market_data.runtime_cache.get(cache_key)
    if cached is not None:
        return cached
    groups = dict(
        _cached_groups(
            tuple(market_data.tickers),
            config.random_state,
            config.proxy_group_count_min,
            config.proxy_group_count_max,
        )
    )
    market_data.runtime_cache[cache_key] = groups
    return groups


def group_neutralize(signal: pd.DataFrame, groups: dict[str, int]) -> pd.DataFrame:
    neutralized = signal.copy()
    grouped_columns: dict[int, list[str]] = {}
    cached_group_columns = signal.attrs.get("group_columns")
    if isinstance(cached_group_columns, dict):
        grouped_columns = cached_group_columns
    else:
        for ticker, group_id in groups.items():
            if ticker in neutralized.columns:
                grouped_columns.setdefault(group_id, []).append(ticker)
        signal.attrs["group_columns"] = grouped_columns
    for columns in grouped_columns.values():
        if not columns:
            continue
        group_mean = neutralized[columns].mean(axis=1)
        neutralized.loc[:, columns] = neutralized[columns].sub(group_mean, axis=0)
    return neutralized


def apply_linear_decay(signal: pd.DataFrame, decay: int) -> pd.DataFrame:
    if decay <= 1:
        return signal.copy()

    weighted_sum: pd.DataFrame | None = None
    weight_totals: pd.DataFrame | None = None
    for lag, weight in enumerate(range(decay, 0, -1)):
        shifted = signal.shift(lag)
        weighted_component = shifted * float(weight)
        valid_component = shifted.notna().astype(np.float32) * float(weight)
        weighted_sum = weighted_component if weighted_sum is None else weighted_sum.add(weighted_component, fill_value=0.0)
        weight_totals = valid_component if weight_totals is None else weight_totals.add(valid_component, fill_value=0.0)

    assert weighted_sum is not None and weight_totals is not None
    decayed = weighted_sum.div(weight_totals.replace(0.0, np.nan))
    return decayed.replace([np.inf, -np.inf], np.nan)


def pre_smooth_signal(signal: pd.DataFrame, window: int) -> pd.DataFrame:
    if window <= 1:
        return signal.copy()
    return signal.rolling(window=window, min_periods=1).mean()


def truncate_signal(signal: pd.DataFrame, truncation: float) -> pd.DataFrame:
    return signal.clip(lower=-float(truncation), upper=float(truncation))


def scale_signal(signal: pd.DataFrame, scale: float) -> pd.DataFrame:
    return signal * float(scale)


def clip_signal_extremes(signal: pd.DataFrame, limit: float) -> pd.DataFrame:
    return signal.clip(lower=-float(limit), upper=float(limit))


def normalize_signal(signal: pd.DataFrame) -> pd.DataFrame:
    gross = signal.abs().sum(axis=1).replace(0.0, np.nan)
    normalized = signal.div(gross, axis=0)
    return normalized.replace([np.inf, -np.inf], np.nan)


def compute_forward_returns(prices: pd.DataFrame, delay: int = 1) -> pd.DataFrame:
    return prices.pct_change(fill_method=None).shift(-delay).replace([np.inf, -np.inf], np.nan)


def get_forward_returns(market_data: MarketData, delay: int = 1) -> pd.DataFrame:
    cache_key = ("forward_returns", delay)
    cached = market_data.runtime_cache.get(cache_key)
    if cached is not None:
        return cached
    forward_returns = compute_forward_returns(market_data.close, delay=delay)
    market_data.runtime_cache[cache_key] = forward_returns
    return forward_returns


def compute_pnl_series(signal: pd.DataFrame, forward_returns: pd.DataFrame) -> pd.Series:
    aligned_signal = signal.reindex_like(forward_returns)
    aligned_returns = forward_returns.reindex_like(aligned_signal)
    pnl_matrix = aligned_signal.mul(aligned_returns).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return pnl_matrix.sum(axis=1).astype(np.float32, copy=False)


def compute_turnover(signal: pd.DataFrame) -> float:
    turnover = signal.diff().abs().sum(axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0).mean()
    return float(np.clip(turnover, 0.0, 5.0))


def prepare_signal(
    raw_signal: pd.DataFrame,
    market_data: MarketData,
    config: EngineConfig,
    audit: bool = False,
    expression_label: str | None = None,
) -> tuple[pd.DataFrame, bool]:
    aligned = raw_signal.reindex(columns=market_data.close.columns).replace([np.inf, -np.inf], np.nan)
    groups = build_proxy_groups(market_data, config)
    group_columns_cache_key = ("neutralization_group_columns", tuple(aligned.columns))
    group_columns = market_data.runtime_cache.get(group_columns_cache_key)
    if group_columns is None:
        computed_columns: dict[int, list[str]] = {}
        for ticker, group_id in groups.items():
            if ticker in aligned.columns:
                computed_columns.setdefault(group_id, []).append(ticker)
        group_columns = computed_columns
        market_data.runtime_cache[group_columns_cache_key] = group_columns
    aligned.attrs["group_columns"] = group_columns
    ranked = cross_sectional_rank(aligned)
    ranked.attrs["group_columns"] = group_columns
    neutralized = group_neutralize(ranked, groups)
    normalized = normalize_signal(neutralized)
    truncated = normalized.copy() if config.no_truncation else truncate_signal(normalized, config.brain_truncation)
    cleaned = truncated.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32, copy=False)
    has_invalid = bool(not np.isfinite(cleaned.to_numpy(dtype=np.float32)).all())
    if audit:
        row_count = config.audit_row_count
        before_group_means: dict[int, float] = {}
        after_group_means: dict[int, float] = {}
        grouped_columns: dict[int, list[str]] = {}
        for ticker, group_id in groups.items():
            if ticker in ranked.columns:
                grouped_columns.setdefault(group_id, []).append(ticker)
        for group_id, columns in list(grouped_columns.items())[:3]:
            before_group_means[group_id] = float(ranked[columns].mean(axis=1).mean())
            after_group_means[group_id] = float(neutralized[columns].mean(axis=1).mean())

        print("Pipeline stages:")
        print("1. Raw alpha computed")
        print("2. Cross-sectional rank applied")
        print("3. Neutralization applied")
        print("4. Normalization applied")
        print("5. Truncation applied" if not config.no_truncation else "5. Truncation skipped")
        if expression_label:
            print(f"Expression: {expression_label}")
        print("Rank check (should be per date across stocks):")
        print(_preview_frame(ranked, row_count))
        print("Group mean before neutralization:", before_group_means)
        print("Group mean after neutralization:", after_group_means)
        print("Normalization: divide-by-sum-abs cross-sectional scaling is active.")
        print("Truncation setting:", "disabled" if config.no_truncation else float(config.brain_truncation))
        print("Signal stats after processing:")
        print("mean:", float(cleaned.mean().mean()))
        print("std:", float(cleaned.std().mean()))
        print("max:", float(cleaned.max().max()))
        print("min:", float(cleaned.min().min()))
        print("Signal distribution:")
        print(cleaned.stack().describe().to_string())
        print("Final signal preview:")
        print(_preview_frame(cleaned, row_count))
    return cleaned, has_invalid


def _sub_universe_columns(market_data: MarketData) -> list[str]:
    cache_key = "sub_universe_columns"
    cached = market_data.runtime_cache.get(cache_key)
    if cached is not None:
        return cached
    liquidity = (market_data.close * market_data.volume).replace([np.inf, -np.inf], np.nan)
    liquidity_rank = liquidity.mean(axis=0).sort_values(ascending=False)
    subset_size = max(3, int(len(liquidity_rank) * 0.35))
    selected = list(liquidity_rank.index[:subset_size])
    market_data.runtime_cache[cache_key] = selected
    return selected


def _sub_universe_signal(signal: pd.DataFrame, market_data: MarketData) -> pd.DataFrame:
    selected = _sub_universe_columns(market_data)
    subset = signal[selected]
    return subset.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32, copy=False)


def brain_pass(metrics: BrainSimulationMetrics, config: EngineConfig) -> bool:
    return bool(
        metrics.sharpe >= config.brain_min_sharpe
        and config.brain_min_turnover <= metrics.turnover <= config.brain_max_turnover
        and metrics.sub_universe_sharpe >= config.brain_min_sub_universe_sharpe
        and metrics.max_corr <= config.hard_correlation_cap
    )


def simulate_brain(
    signal: pd.DataFrame,
    market_data: MarketData,
    config: EngineConfig,
    train_sharpe: float,
    test_sharpe: float,
    stability_score: float,
    regime_score: float,
    max_corr: float,
    expression_depth: int = 0,
    prepared_signal: pd.DataFrame | None = None,
    portfolio_returns: pd.Series | None = None,
    mean_return: float | None = None,
    audit: bool = False,
    expression_label: str | None = None,
) -> BrainSimulationMetrics:
    del expression_depth
    if prepared_signal is None:
        prepared_signal, has_invalid = prepare_signal(
            signal,
            market_data,
            config,
            audit=audit,
            expression_label=expression_label,
        )
    else:
        has_invalid = bool(not np.isfinite(prepared_signal.to_numpy(dtype=np.float32)).all())
    if has_invalid:
        return BrainSimulationMetrics(
            sharpe=-999.0,
            fitness=-999.0,
            turnover=1.0,
            sub_universe_sharpe=-999.0,
            max_corr=float(max_corr),
            passed=False,
            rejection_reason="signal_contains_nan",
        )

    forward_returns = get_forward_returns(market_data, delay=config.brain_delay)
    portfolio_returns = (
        compute_pnl_series(prepared_signal, forward_returns) if portfolio_returns is None else portfolio_returns
    )
    if portfolio_returns.isna().any():
        return BrainSimulationMetrics(
            sharpe=-999.0,
            fitness=-999.0,
            turnover=1.0,
            sub_universe_sharpe=-999.0,
            max_corr=float(max_corr),
            passed=False,
            rejection_reason="pnl_contains_nan",
        )

    sharpe = annualized_sharpe(portfolio_returns)
    turnover = compute_turnover(prepared_signal)

    sub_signal = _sub_universe_signal(prepared_signal, market_data)
    sub_forward_returns = forward_returns[sub_signal.columns]
    sub_returns = compute_pnl_series(sub_signal, sub_forward_returns)
    sub_universe_sharpe = annualized_sharpe(sub_returns)

    mean_return = float(portfolio_returns.mean()) if mean_return is None else float(mean_return)
    fitness = float(sharpe * np.sqrt(abs(mean_return) / max(turnover, 1e-12)))

    if audit:
        row_count = config.audit_row_count
        print("Returns head:")
        print(_preview_frame(forward_returns, row_count))
        print("PnL stats:")
        print(portfolio_returns.describe().to_string())
        print("Sharpe:", float(sharpe))
        print("Turnover:", float(turnover))
        print("Fitness inputs:")
        print("Sharpe:", float(sharpe))
        print("Mean return:", mean_return)
        print("Turnover:", float(turnover))
        print("Train Sharpe:", float(train_sharpe))
        print("Test Sharpe:", float(test_sharpe))
        print("Stability Score:", float(stability_score))
        print("Regime Score:", float(regime_score))
        print("Fitness:", float(fitness))
        print("Gate thresholds:")
        print("Sharpe threshold:", float(config.brain_min_sharpe))
        print("Turnover bounds:", (float(config.brain_min_turnover), float(config.brain_max_turnover)))
        print("Correlation threshold:", float(config.hard_correlation_cap))
        if max_corr > config.hard_correlation_cap:
            print("Correlation penalty applied")

    metrics = BrainSimulationMetrics(
        sharpe=float(sharpe),
        fitness=float(fitness),
        turnover=float(turnover),
        sub_universe_sharpe=float(sub_universe_sharpe),
        max_corr=float(max_corr),
        passed=False,
        rejection_reason=None,
    )
    metrics.passed = brain_pass(metrics, config)
    if not metrics.passed:
        if metrics.turnover < config.brain_min_turnover:
            metrics.rejection_reason = "brain_turnover_too_low"
        elif metrics.turnover > config.brain_max_turnover:
            metrics.rejection_reason = "brain_turnover_too_high"
        elif metrics.sharpe < config.brain_min_sharpe:
            metrics.rejection_reason = "brain_sharpe_fail"
        elif metrics.sub_universe_sharpe < config.brain_min_sub_universe_sharpe:
            metrics.rejection_reason = "brain_sub_universe_fail"
        elif metrics.max_corr > config.hard_correlation_cap:
            metrics.rejection_reason = "brain_correlation_fail"
        else:
            metrics.rejection_reason = "brain_gate_fail"
    return metrics
