from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

LOOKBACKS: tuple[int, ...] = (5, 10, 20, 60)
PREFERRED_LOOKBACKS: tuple[int, ...] = (20, 60)
RAW_VARIABLES: tuple[str, ...] = ("close", "open", "high", "low", "vwap", "volume", "adv20", "returns")
EXTENDED_VARIABLES: tuple[str, ...] = ()
DERIVED_VARIABLES: tuple[str, ...] = (
    "price_position",
    "volume_spike",
    "volatility_regime",
    "momentum_signal",
)
ALLOWED_VARIABLES: tuple[str, ...] = RAW_VARIABLES + EXTENDED_VARIABLES
ALLOWED_TIME_OPERATORS: tuple[str, ...] = (
    "ts_rank",
    "ts_mean",
    "ts_min",
    "ts_max",
    "delta",
    "ts_delay",
    "correlation",
    "covariance",
    "stddev",
)
ALLOWED_UNARY_OPERATORS: tuple[str, ...] = ("rank", "sign")
ALLOWED_OPERATORS: tuple[str, ...] = ALLOWED_UNARY_OPERATORS + ALLOWED_TIME_OPERATORS
CONCEPT_TAGS: tuple[str, ...] = ("momentum", "reversal", "volatility", "volume", "hybrid")
REGIME_LABELS: tuple[str, ...] = ("high_vol", "low_vol")
FEATURE_EXPANSIONS: dict[str, str] = {
    "price_position": "(close / ts_mean(close, 10))",
    "volume_spike": "(volume / ts_mean(volume, 5))",
    "volatility_regime": "ts_std_dev(returns, 10)",
    "momentum_signal": "ts_mean(returns, 5)",
}
DEFAULT_UNIVERSE: tuple[str, ...] = (
    "AAPL",
    "MSFT",
    "AMZN",
    "NVDA",
    "GOOGL",
    "META",
    "TSLA",
    "JPM",
    "XOM",
    "UNH",
    "LLY",
    "AVGO",
    "COST",
    "PG",
    "HD",
    "MA",
    "ABBV",
    "PEP",
    "KO",
    "MRK",
)


@dataclass(slots=True)
class EngineConfig:
    model: str = "phi"
    ollama_url: str = "http://localhost:11434/api/generate"
    tickers: tuple[str, ...] = DEFAULT_UNIVERSE
    ticker_source: str = "static"
    max_tickers: int | None = None
    start: str = "2021-01-01"
    end: str | None = None
    llm_seed_count: int = 8
    random_seed_count: int = 24
    research_ideas: tuple[str, ...] = ()
    research_ideas_file: str | None = None
    population_size: int = 120
    generations: int = 12
    elite_count: int = 2
    selection_fraction: float = 0.25
    survivor_fraction: float = 0.2
    guided_parent_count: int = 10
    guided_database_limit: int = 600
    ml_score_enabled: bool = True
    ml_score_threshold: float = -0.05
    ml_min_train_records: int = 10
    ml_hidden_layer_sizes: tuple[int, ...] = (24, 12)
    portfolio_top_n_min: int = 5
    portfolio_top_n_max: int = 10
    portfolio_weighting: str = "equal"
    portfolio_regression_ridge: float = 1e-3
    correlation_threshold: float = 0.45
    hard_correlation_cap: float = 0.70
    max_expression_depth: int = 8
    max_operator_count: int = 12
    max_expression_length: int = 260
    max_addition_terms: int = 2
    max_rank_nesting: int = 2
    batch_size: int = 32
    parser_cache_size: int = 2048
    evaluation_cache_limit: int = 512
    evaluation_workers: int = 0
    parallel_min_candidates: int = 24
    random_state: int = 7
    storage_path: str = "alpha_results.db"
    csv_export_path: str = "alpha_results.csv"
    checkpoint_path: str = "artifacts/alpha_checkpoint.json"
    request_timeout: int = 60
    max_annualized_volatility: float = 1.20
    min_stability_score: float = 0.25
    min_regime_score: float = 0.20
    min_test_sharpe: float = -0.20
    overfit_gap_threshold: float = 0.90
    overfit_ratio_floor: float = 0.45
    train_fraction: float = 0.70
    volatility_penalty_weight: float = 0.30
    correlation_penalty_weight: float = 0.70
    novelty_weight: float = 0.50
    stability_weight: float = 0.30
    regime_weight: float = 0.30
    concept_diversity_weight: float = 0.20
    failure_similarity_weight: float = 0.35
    overfit_penalty_weight: float = 0.45
    diversity_selection_penalty: float = 1.05
    concept_selection_bonus: float = 0.30
    regime_lookback: int = 20
    memory_similarity_threshold: float = 0.55
    max_memory_records: int = 800
    embedding_behavior_points: int = 16
    max_clusters: int = 8
    min_clusters: int = 2
    novelty_selection_bonus: float = 0.45
    novelty_soft_corr_bypass: float = 0.80
    exploration_start: float = 0.75
    exploitation_end: float = 0.25
    min_history: int = 1000
    top_k_print: int = 5
    max_submissions_per_run: int = 3
    brain_universe_label: str = "TOP3000 USA"
    brain_submit_enabled: bool = False
    brain_credentials_path: str = "credentials.worldquant.json"
    brain_submit_region: str = "USA"
    brain_submit_universe: str = "TOP3000"
    brain_submit_poll_seconds: int = 10
    brain_submit_timeout_seconds: int = 1800
    brain_submit_pasteurization: str = "ON"
    brain_submit_nan_handling: str = "OFF"
    brain_delay: int = 1
    brain_decay: int = 4
    brain_truncation: float = 0.08
    brain_signal_scale: float = 1.0
    brain_pre_smooth_window: int = 1
    brain_final_clip: float = 1.0
    brain_neutralization: str = "Subindustry"
    proxy_group_count_min: int = 10
    proxy_group_count_max: int = 20
    brain_min_sharpe: float = 1.25
    brain_min_fitness: float = 1.0
    brain_min_turnover: float = 0.01
    brain_max_turnover: float = 0.70
    brain_early_reject_turnover: float = 1.20
    brain_min_sub_universe_sharpe: float = 0.48
    preferred_universe_size: int = 3000
    preferred_universe_size_max: int = 5000
    download_chunk_size: int = 200
    liquidity_download_chunk_size: int = 500
    liquidity_history_buffer_days: int = 120
    liquidity_lookback_sessions: int = 60
    liquidity_min_observations: int = 20
    data_quality_lookback_sessions: int = 60
    min_data_coverage: float = 0.90
    penny_stock_threshold: float = 5.0
    min_average_volume: float = 250000.0
    min_average_dollar_volume: float = 10000000.0
    market_data_period: str = "10y"
    universe_cache_version: int = 2
    seed_from_memory_count: int = 12
    best_mutation_count: int = 18
    audit_evaluation: bool = False
    debug_alpha_expression: str | None = None
    audit_row_count: int = 5
    no_truncation: bool = False
    fresh_run: bool = False
    resume: bool = False
    continuous: bool = False
    loop_sleep_seconds: int = 300
    max_continuous_cycles: int | None = None

    @property
    def output_dir(self) -> Path:
        return Path(self.storage_path).resolve().parent

    @property
    def best_alphas_path(self) -> Path:
        return self.output_dir / "best_alphas.json"

    @property
    def failed_patterns_path(self) -> Path:
        return self.output_dir / "failed_patterns.json"

    @property
    def operator_scores_path(self) -> Path:
        return self.output_dir / "operator_scores.json"

    @property
    def correlation_stats_path(self) -> Path:
        return self.output_dir / "correlation_stats.json"

    @property
    def brain_results_path(self) -> Path:
        return self.output_dir / "brain_results.json"

    @property
    def universe_cache_path(self) -> Path:
        return self.output_dir / "universe_cache.json"


@dataclass(slots=True)
class MarketData:
    close: pd.DataFrame
    returns: pd.DataFrame
    volume: pd.DataFrame
    features: dict[str, pd.DataFrame] = field(default_factory=dict)
    runtime_cache: dict[str, object] = field(default_factory=dict, repr=False)

    @property
    def tickers(self) -> list[str]:
        return [str(col) for col in self.close.columns]

    @property
    def index(self) -> pd.Index:
        return self.close.index

    def resolve_feature(self, name: str) -> pd.DataFrame:
        if hasattr(self, name):
            value = getattr(self, name)
            if isinstance(value, pd.DataFrame):
                return value
        if name in self.features:
            return self.features[name]
        raise KeyError(f"Unknown feature requested: {name}")


@dataclass(slots=True)
class AlphaMetrics:
    sharpe: float
    train_sharpe: float
    test_sharpe: float
    volatility: float
    mean_return: float
    correlation_penalty: float
    novelty_score: float
    stability_score: float
    regime_score: float
    concept_diversity_bonus: float
    failure_similarity_penalty: float
    overfit_penalty: float
    max_correlation: float
    turnover: float
    sub_universe_sharpe: float
    high_vol_sharpe: float
    low_vol_sharpe: float
    brain_fitness: float
    brain_passed: bool
    research_valid: bool
    near_miss_score: float
    brain_rejection_reason: str | None
    concept_tag: str
    cluster_id: int
    cluster_density: float
    best_regime: str
    fitness: float
    is_valid: bool = True
    rejection_reason: str | None = None


@dataclass(slots=True)
class AlphaCandidate:
    expression: str
    generation: int = 0
    origin: str = "seed"
    parents: tuple[str, str] | None = None
    metrics: AlphaMetrics | None = None
    daily_returns: pd.Series | None = None
    metadata: dict[str, str | float | int] = field(default_factory=dict)

    @property
    def fitness(self) -> float:
        if self.metrics is None:
            return float("-inf")
        return float(self.metrics.fitness)


@dataclass(slots=True)
class MemoryRecord:
    expression: str
    concept_tag: str
    fitness: float
    train_sharpe: float
    test_sharpe: float
    rejection_reason: str | None


@dataclass(slots=True)
class ClusterState:
    assignments: dict[str, int] = field(default_factory=dict)
    densities: dict[int, float] = field(default_factory=dict)
    distances: dict[str, float] = field(default_factory=dict)
    novelty: dict[str, float] = field(default_factory=dict)
    scarce_clusters: set[int] = field(default_factory=set)
    crowded_clusters: set[int] = field(default_factory=set)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def get_rng(seed: int) -> random.Random:
    return random.Random(seed)


def chunked(items: Sequence[AlphaCandidate], size: int) -> Iterator[list[AlphaCandidate]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def annualized_sharpe(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return 0.0
    volatility = float(clean.std(ddof=0))
    if volatility <= 1e-12:
        return 0.0
    mean_return = float(clean.mean())
    return math.sqrt(periods_per_year) * mean_return / volatility


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    clean = returns.replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return 0.0
    return float(clean.std(ddof=0)) * math.sqrt(periods_per_year)


def ensure_float32(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype(np.float32, copy=False)


def safe_corr(series_a: pd.Series, series_b: pd.Series) -> float:
    aligned = pd.concat([series_a, series_b], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(aligned) < 20:
        return 0.0
    corr = aligned.iloc[:, 0].corr(aligned.iloc[:, 1])
    if corr is None or np.isnan(corr):
        return 0.0
    return float(corr)


def expression_token_set(expression: str) -> set[str]:
    tokens = (
        expression.replace("(", " ")
        .replace(")", " ")
        .replace(",", " ")
        .replace("?", " ? ")
        .replace(":", " : ")
        .replace(">", " > ")
        .replace("<", " < ")
        .replace("+", " + ")
        .replace("-", " - ")
        .replace("*", " * ")
        .replace("/", " / ")
        .split()
    )
    return {token for token in tokens if token}


def jaccard_distance(left: Iterable[str], right: Iterable[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 0.0
    return 1.0 - (len(left_set & right_set) / len(union))


def infer_concept_tag(expression: str) -> str:
    tokens = expression_token_set(expression)
    scores = {tag: 0.0 for tag in CONCEPT_TAGS if tag != "hybrid"}

    if {"vwap", "close", "volume", "adv20", "*"}.issubset(tokens):
        return "hybrid"
    if "stddev" in tokens and "returns" in tokens and not ({"correlation", "covariance"} & tokens):
        return "volatility"
    if {"volume", "ts_mean", "returns", "/", "*"}.issubset(tokens):
        return "volume"

    if "delta" in tokens or "returns" in tokens or "ts_rank" in tokens:
        scores["momentum"] += 2.0
    if "ts_rank" in tokens and "ts_delay" in tokens and "close" in tokens:
        scores["momentum"] += 1.5
    if "ts_delay" in tokens or "vwap" in tokens:
        scores["reversal"] += 1.5
    if "ts_delay" in tokens and ("returns" in tokens or "delta" in tokens or "close" in tokens):
        scores["reversal"] += 1.0
    if "stddev" in tokens or "covariance" in tokens or "correlation" in tokens:
        scores["volatility"] += 3.0
    if "volume" in tokens or "adv20" in tokens:
        scores["volume"] += 2.0
    if "/" in tokens and "adv20" in tokens:
        scores["volume"] += 1.0
    if "-" in tokens and "vwap" in tokens and "close" in tokens:
        scores["reversal"] += 0.75
    if "*" in tokens and ("volume" in tokens or "adv20" in tokens):
        scores["momentum"] += 0.5
        scores["volume"] += 0.5
    if "ts_mean" in tokens and "close" in tokens:
        scores["reversal"] += 0.5

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_tag, best_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0
    positive_count = sum(score > 0.0 for score in scores.values())
    if best_score <= 0.0:
        return "hybrid"
    if positive_count >= 2 and (best_score - second_score) < 1.0:
        return "hybrid"
    return best_tag


def concept_distance(left: str, right: str) -> float:
    if left == right:
        return 0.0
    if "hybrid" in {left, right}:
        return 0.65
    return 1.0
