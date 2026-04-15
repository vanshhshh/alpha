from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.utils import AlphaCandidate, safe_corr


def compute_alpha_returns(alpha: AlphaCandidate, data=None) -> pd.Series:
    if alpha.daily_returns is None:
        raise ValueError(f"Alpha '{alpha.expression}' does not have cached returns.")
    return alpha.daily_returns


def compute_correlation_matrix(alphas: list[AlphaCandidate]) -> pd.DataFrame:
    columns: dict[str, pd.Series] = {}
    for index, alpha in enumerate(alphas):
        if alpha.daily_returns is None:
            continue
        columns[f"alpha_{index}"] = alpha.daily_returns
    if not columns:
        return pd.DataFrame()
    return pd.DataFrame(columns).corr().abs().fillna(0.0)


def correlation_penalty(
    alpha: AlphaCandidate,
    pool: list[AlphaCandidate],
    threshold: float = 0.6,
) -> float:
    if alpha.daily_returns is None:
        return 0.0

    correlations = [
        abs(safe_corr(alpha.daily_returns, other.daily_returns))
        for other in pool
        if other.expression != alpha.expression and other.daily_returns is not None
    ]
    if not correlations:
        return 0.0

    correlation_array = np.asarray(correlations, dtype=float)
    excess = np.clip(correlation_array - threshold, 0.0, None)
    return float((0.60 * excess.mean()) + (0.40 * correlation_array.max()))
