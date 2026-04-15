from __future__ import annotations

import numpy as np
import pandas as pd


def benchmark_returns(market_data) -> pd.Series:
    return market_data.returns.mean(axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def realized_volatility(benchmark: pd.Series, lookback: int) -> pd.Series:
    return benchmark.rolling(lookback, min_periods=lookback).std(ddof=0)


def volatility_threshold(realized_vol: pd.Series) -> float:
    valid = realized_vol.replace([np.inf, -np.inf], np.nan).dropna()
    if valid.empty:
        return 0.0
    return float(valid.median())


def detect_regime_series(market_data, lookback: int) -> tuple[pd.Series, pd.Series, float]:
    benchmark = benchmark_returns(market_data)
    realized_vol = realized_volatility(benchmark, lookback)
    threshold = volatility_threshold(realized_vol)
    regime = pd.Series(
        np.where(realized_vol > threshold, "high_vol", "low_vol"),
        index=realized_vol.index,
        dtype="object",
    )
    regime = regime.where(realized_vol.notna(), other="unassigned")
    return regime, realized_vol, threshold


def build_regime_masks(market_data, lookback: int) -> dict[str, pd.Series]:
    regime_series, _, _ = detect_regime_series(market_data, lookback)
    return {
        "high_vol": regime_series.eq("high_vol"),
        "low_vol": regime_series.eq("low_vol"),
    }


def current_market_regime(market_data, lookback: int) -> tuple[str, float, float]:
    regime_series, realized_vol, threshold = detect_regime_series(market_data, lookback)
    valid = realized_vol.dropna()
    if valid.empty:
        return "unassigned", 0.0, threshold
    latest_index = valid.index[-1]
    return str(regime_series.loc[latest_index]), float(valid.loc[latest_index]), threshold
