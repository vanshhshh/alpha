from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.brain_simulator import compute_pnl_series, get_forward_returns, prepare_signal
from alpha_engine.utils import annualized_sharpe, annualized_volatility


def backtest_signal(
    signal: pd.DataFrame,
    market_data,
    config,
    train_fraction: float = 0.70,
    audit: bool = False,
    expression_label: str | None = None,
) -> tuple[pd.Series, float, float, float, float, float, pd.DataFrame, bool]:
    prepared_signal, has_invalid = prepare_signal(
        signal,
        market_data,
        config,
        audit=audit,
        expression_label=expression_label,
    )
    forward_returns = get_forward_returns(market_data, delay=config.brain_delay)
    daily_returns = compute_pnl_series(prepared_signal, forward_returns)

    split_index = max(1, min(len(daily_returns) - 1, int(len(daily_returns) * train_fraction)))
    train_returns = daily_returns.iloc[:split_index]
    test_returns = daily_returns.iloc[split_index:]

    sharpe = annualized_sharpe(daily_returns)
    train_sharpe = annualized_sharpe(train_returns)
    test_sharpe = annualized_sharpe(test_returns)
    volatility = annualized_volatility(daily_returns)
    mean_return = float(daily_returns.mean()) * 252.0
    return (
        daily_returns.astype(np.float32, copy=False),
        sharpe,
        volatility,
        mean_return,
        train_sharpe,
        test_sharpe,
        prepared_signal,
        has_invalid or bool(daily_returns.isna().any()),
    )
