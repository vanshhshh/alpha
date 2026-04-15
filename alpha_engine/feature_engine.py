from __future__ import annotations

import pandas as pd

from alpha_engine.utils import MarketData, ensure_float32


def build_feature_library(market_data: MarketData) -> dict[str, pd.DataFrame]:
    close = market_data.close
    returns = market_data.returns
    volume = market_data.volume
    vwap = market_data.features.get("vwap", close)
    adv20 = market_data.features.get("adv20", volume.rolling(20, min_periods=20).mean())

    close_mean_10 = close.rolling(10, min_periods=10).mean()
    volume_mean_5 = volume.rolling(5, min_periods=5).mean()
    volatility_10 = returns.rolling(10, min_periods=10).std(ddof=0)
    momentum_5 = returns.rolling(5, min_periods=5).mean()
    close_rank = close.rank(axis=1, pct=True, method="average")
    volume_rank = volume.rank(axis=1, pct=True, method="average")
    vwap_rank = vwap.rank(axis=1, pct=True, method="average")
    dollar_volume = close.mul(volume)
    adv20_ratio = volume.divide(adv20.where(adv20.abs() > 1e-6))

    features = {
        "price_position": close.divide(close_mean_10.where(close_mean_10.abs() > 1e-6)),
        "volume_spike": volume.divide(volume_mean_5.where(volume_mean_5.abs() > 1e-6)),
        "volatility_regime": volatility_10,
        "momentum_signal": momentum_5,
        "close_rank": close_rank,
        "volume_rank": volume_rank,
        "vwap_rank": vwap_rank,
        "dollar_volume": dollar_volume,
        "adv20_ratio": adv20_ratio,
    }
    return {name: ensure_float32(frame) for name, frame in features.items()}


def attach_feature_library(market_data: MarketData) -> MarketData:
    features = dict(market_data.features)
    features.update(build_feature_library(market_data))
    runtime_cache = market_data.runtime_cache
    runtime_cache["feature_cache_ready"] = True
    runtime_cache["feature_names"] = tuple(sorted(features.keys()))
    return MarketData(
        close=market_data.close,
        returns=market_data.returns,
        volume=market_data.volume,
        features=features,
        runtime_cache=runtime_cache,
    )
