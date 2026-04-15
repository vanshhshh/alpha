from __future__ import annotations

import json
import logging
import re

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup

from alpha_engine.feature_engine import attach_feature_library
from alpha_engine.utils import EngineConfig, MarketData, ensure_float32


LOGGER = logging.getLogger(__name__)
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
}
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NASDAQ_LISTED_URLS = (
    "ftp://ftp.nasdaqtrader.com/SymbolDirectory/nasdaqlisted.txt",
    "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt",
)
OTHER_LISTED_URLS = (
    "ftp://ftp.nasdaqtrader.com/SymbolDirectory/otherlisted.txt",
    "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt",
)
VALID_TICKER_RE = re.compile(r"^[A-Z][A-Z0-9-]{0,5}$")
EXCLUDED_SYMBOL_SUFFIXES: tuple[str, ...] = ("-W", "-U", "-R")
EQUITY_INCLUDE_RE = re.compile(
    r"(common stock|common shares|ordinary shares|ordinary share|subordinate voting shares|limited voting shares|beneficial interest)",
    flags=re.IGNORECASE,
)
EQUITY_EXCLUDE_RE = re.compile(
    r"(etf|etn|warrant|rights?\b|units?\b|depositary|preferred|notes?\b|bond|debenture|acquisition|nextshares|adr\b|ads\b)",
    flags=re.IGNORECASE,
)


def _extract_field(raw: pd.DataFrame, field_name: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        field = raw[field_name].copy()
        field.columns = [str(col) for col in field.columns]
        return field

    if field_name not in raw.columns:
        raise KeyError(f"Missing field '{field_name}' in downloaded market data.")
    ticker = tickers[0]
    return raw[[field_name]].rename(columns={field_name: ticker})


def _read_exchange_file(urls: tuple[str, ...]) -> pd.DataFrame:
    last_error: Exception | None = None
    for url in urls:
        try:
            return pd.read_csv(url, sep="|")
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(f"Unable to download exchange symbol file from {urls!r}") from last_error


def _fetch_sp500_tickers() -> list[str]:
    response = requests.get(SP500_URL, headers=DEFAULT_HEADERS, timeout=30)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    table = soup.find("table", {"id": "constituents"}) or soup.find("table", {"class": "wikitable"})
    if table is None:
        raise RuntimeError("Unable to locate S&P 500 constituents table on Wikipedia.")

    rows = table.find_all("tr")
    if not rows:
        return []
    headers = [header.get_text(strip=True) for header in rows[0].find_all(["th", "td"])]
    try:
        symbol_index = headers.index("Symbol")
    except ValueError as exc:
        raise RuntimeError("Wikipedia S&P 500 table is missing the Symbol column.") from exc

    tickers: list[str] = []
    for row in rows[1:]:
        cells = row.find_all(["th", "td"])
        if len(cells) <= symbol_index:
            continue
        tickers.append(cells[symbol_index].get_text(strip=True))
    return tickers


def _fetch_nasdaq_tickers() -> list[str]:
    frame = _read_exchange_file(NASDAQ_LISTED_URLS)
    if "Test Issue" in frame.columns:
        frame = frame[frame["Test Issue"] != "Y"]
    if "ETF" in frame.columns:
        frame = frame[frame["ETF"] != "Y"]
    if "NextShares" in frame.columns:
        frame = frame[frame["NextShares"] != "Y"]
    frame = _filter_to_common_equities(frame, symbol_column="Symbol", name_column="Security Name")
    symbols = frame.get("Symbol", pd.Series(dtype=str)).astype(str).tolist()
    return symbols


def _fetch_other_listed_tickers() -> list[str]:
    frame = _read_exchange_file(OTHER_LISTED_URLS)
    if "Test Issue" in frame.columns:
        frame = frame[frame["Test Issue"] != "Y"]
    if "ETF" in frame.columns:
        frame = frame[frame["ETF"] != "Y"]
    frame = _filter_to_common_equities(frame, symbol_column="ACT Symbol", name_column="Security Name")
    symbols = frame.get("ACT Symbol", pd.Series(dtype=str)).astype(str).tolist()
    return symbols


def _is_probable_common_equity(symbol: str, security_name: str) -> bool:
    normalized_symbol = str(symbol).strip().upper()
    normalized_name = str(security_name).strip().lower()
    if not normalized_symbol or not normalized_name:
        return False
    if any(normalized_symbol.endswith(suffix) for suffix in EXCLUDED_SYMBOL_SUFFIXES):
        return False
    if EQUITY_EXCLUDE_RE.search(normalized_name):
        return False
    if not EQUITY_INCLUDE_RE.search(normalized_name):
        return False
    return True


def _filter_to_common_equities(frame: pd.DataFrame, symbol_column: str, name_column: str) -> pd.DataFrame:
    if symbol_column not in frame.columns or name_column not in frame.columns:
        return frame
    mask = frame.apply(
        lambda row: _is_probable_common_equity(row.get(symbol_column, ""), row.get(name_column, "")),
        axis=1,
    )
    return frame[mask].copy()


def _clean_ticker(ticker: str) -> str | None:
    cleaned = str(ticker).strip().upper().replace(".", "-")
    if not cleaned or cleaned in {"NAN", "NONE", "FILE", "CREATION", "TIME"}:
        return None
    if not VALID_TICKER_RE.match(cleaned):
        return None
    return cleaned


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        ordered.append(item)
    return ordered


def _target_ticker_count(config: EngineConfig) -> int | None:
    if config.max_tickers is not None:
        return config.max_tickers
    if config.ticker_source == "broad_us":
        return config.preferred_universe_size_max
    if config.ticker_source == "top3000_us":
        return config.preferred_universe_size
    return None


def _save_universe_cache(config: EngineConfig, source: str, tickers: list[str]) -> None:
    payload = {
        "version": config.universe_cache_version,
        "source": source,
        "count": len(tickers),
        "tickers": tickers,
    }
    config.universe_cache_path.parent.mkdir(parents=True, exist_ok=True)
    config.universe_cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_universe_cache(config: EngineConfig, source: str, target_count: int | None) -> tuple[str, ...] | None:
    cache_path = config.universe_cache_path
    if not cache_path.exists():
        return None
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if payload.get("version") != config.universe_cache_version:
        return None
    if not isinstance(payload, dict) or payload.get("source") != source:
        return None
    tickers = payload.get("tickers")
    if not isinstance(tickers, list):
        return None
    cleaned = [ticker for ticker in tickers if isinstance(ticker, str) and ticker]
    if not cleaned:
        return None
    if target_count is not None:
        if len(cleaned) < target_count:
            return None
        cleaned = cleaned[:target_count]
    LOGGER.info("Loaded %s cached tickers for source '%s'.", len(cleaned), source)
    return tuple(cleaned)


def _fetch_broad_us_tickers() -> list[str]:
    return _fetch_sp500_tickers() + _fetch_nasdaq_tickers() + _fetch_other_listed_tickers()


def _score_tickers_by_liquidity(tickers: list[str], config: EngineConfig) -> pd.Series:
    score_frames: list[pd.Series] = []
    batch_size = max(config.download_chunk_size, config.liquidity_download_chunk_size)
    total_batches = max(1, (len(tickers) + batch_size - 1) // batch_size)
    for batch_index, start in enumerate(range(0, len(tickers), batch_size), start=1):
        batch = tuple(tickers[start : start + batch_size])
        LOGGER.info(
            "Scoring liquidity batch %s/%s (%s tickers).",
            batch_index,
            total_batches,
            len(batch),
        )
        raw = yf.download(
            tickers=list(batch),
            period=f"{config.liquidity_history_buffer_days}d",
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=True,
        )
        if raw.empty:
            continue
        close = _extract_field(raw, "Close", batch).sort_index().ffill()
        volume = _extract_field(raw, "Volume", batch).sort_index().fillna(0.0)
        dollar_volume = close.mul(volume).replace([float("inf"), -float("inf")], pd.NA)
        recent = dollar_volume.tail(config.liquidity_lookback_sessions)
        observations = recent.notna().sum(axis=0)
        score = recent.mean(axis=0, skipna=True)
        score = score[observations >= config.liquidity_min_observations].dropna()
        if not score.empty:
            score_frames.append(score.astype(float))
    if not score_frames:
        raise RuntimeError("Unable to compute liquidity scores for the requested universe.")
    scores = pd.concat(score_frames)
    scores = scores[~scores.index.duplicated(keep="last")]
    return scores.sort_values(ascending=False)


def _build_top_liquidity_universe(config: EngineConfig, target_count: int) -> list[str]:
    broad_us = _dedupe_preserve_order(
        [cleaned_ticker for ticker in _fetch_broad_us_tickers() if (cleaned_ticker := _clean_ticker(ticker)) is not None]
    )
    if not broad_us:
        raise RuntimeError("Broad US universe construction returned no candidates.")
    scores = _score_tickers_by_liquidity(broad_us, config)
    broad_us_set = set(broad_us)
    selected = [ticker for ticker in scores.index.tolist() if ticker in broad_us_set][:target_count]
    if len(selected) < target_count:
        LOGGER.warning(
            "Top liquidity builder only found %s valid tickers for target size %s.",
            len(selected),
            target_count,
        )
    return selected


def resolve_tickers(config: EngineConfig) -> tuple[str, ...]:
    if config.ticker_source == "static":
        return config.tickers

    target_count = _target_ticker_count(config)
    cached = _load_universe_cache(config, config.ticker_source, target_count)
    if cached is not None:
        return cached

    if config.ticker_source == "sp500":
        raw_tickers = _fetch_sp500_tickers()
    elif config.ticker_source == "broad_us":
        raw_tickers = _fetch_broad_us_tickers()
    elif config.ticker_source == "top3000_us":
        target = target_count or config.preferred_universe_size
        LOGGER.info(
            "Building liquidity-ranked universe '%s' with target size %s. First build may take several minutes.",
            config.ticker_source,
            target,
        )
        selected = _build_top_liquidity_universe(config, target)
        if not selected:
            raise RuntimeError("Ticker source 'top3000_us' produced no valid symbols.")
        _save_universe_cache(config, config.ticker_source, selected)
        LOGGER.info("Resolved %s liquidity-ranked tickers from source '%s'.", len(selected), config.ticker_source)
        return tuple(selected)
    else:
        raise ValueError(f"Unsupported ticker source: {config.ticker_source}")

    cleaned = _dedupe_preserve_order(
        [cleaned_ticker for ticker in raw_tickers if (cleaned_ticker := _clean_ticker(ticker)) is not None]
    )
    if target_count is not None:
        cleaned = cleaned[:target_count]

    if not cleaned:
        raise RuntimeError(f"Ticker source '{config.ticker_source}' produced no valid symbols.")

    _save_universe_cache(config, config.ticker_source, cleaned)
    LOGGER.info("Resolved %s tickers from source '%s'.", len(cleaned), config.ticker_source)
    return tuple(cleaned)


def _download_batches(tickers: tuple[str, ...], config: EngineConfig) -> dict[str, pd.DataFrame]:
    fields = ("Open", "High", "Low", "Close", "Volume")
    collected: dict[str, list[pd.DataFrame]] = {field: [] for field in fields}
    ticker_list = list(tickers)
    for start in range(0, len(ticker_list), config.download_chunk_size):
        batch = tuple(ticker_list[start : start + config.download_chunk_size])
        raw = yf.download(
            tickers=list(batch),
            start=config.start,
            end=config.end,
            interval="1d",
            auto_adjust=True,
            progress=False,
            group_by="column",
            threads=False,
        )
        if raw.empty:
            continue
        for field_name in fields:
            collected[field_name].append(_extract_field(raw, field_name, batch).sort_index())
    merged: dict[str, pd.DataFrame] = {}
    for field_name, frames in collected.items():
        if not frames:
            raise RuntimeError(f"No market data returned for field '{field_name}'.")
        merged[field_name] = pd.concat(frames, axis=1)
        merged[field_name] = merged[field_name].loc[:, ~merged[field_name].columns.duplicated()].sort_index(axis=1)
    return merged


def _recent_window(frame: pd.DataFrame, lookback: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    return frame.tail(min(len(frame.index), max(lookback, 1)))


def _quality_metrics(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    config: EngineConfig,
) -> pd.DataFrame:
    recent_open = _recent_window(open_, config.data_quality_lookback_sessions)
    recent_high = _recent_window(high, config.data_quality_lookback_sessions)
    recent_low = _recent_window(low, config.data_quality_lookback_sessions)
    recent_close = _recent_window(close, config.data_quality_lookback_sessions)
    recent_volume = _recent_window(volume, config.data_quality_lookback_sessions)

    price_coverage = pd.concat(
        [
            recent_open.notna().mean(axis=0).rename("open_coverage"),
            recent_high.notna().mean(axis=0).rename("high_coverage"),
            recent_low.notna().mean(axis=0).rename("low_coverage"),
            recent_close.notna().mean(axis=0).rename("close_coverage"),
        ],
        axis=1,
    )
    combined_price_coverage = price_coverage.mean(axis=1)
    average_price = recent_close.mean(axis=0, skipna=True).rename("average_price")
    average_volume = recent_volume.mean(axis=0, skipna=True).rename("average_volume")
    average_dollar_volume = recent_close.mul(recent_volume).mean(axis=0, skipna=True).rename("average_dollar_volume")
    history_count = close.notna().sum(axis=0).rename("history_count")

    return pd.concat(
        [
            price_coverage,
            combined_price_coverage.rename("combined_price_coverage"),
            average_price,
            average_volume,
            average_dollar_volume,
            history_count,
        ],
        axis=1,
    ).replace([float("inf"), -float("inf")], pd.NA)


def _filter_quality_columns(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    config: EngineConfig,
) -> tuple[list[str], pd.DataFrame]:
    metrics = _quality_metrics(open_, high, low, close, volume, config)
    if metrics.empty:
        return [], metrics

    valid_coverage = metrics["combined_price_coverage"].fillna(0.0) >= config.min_data_coverage
    valid_history = metrics["history_count"].fillna(0.0) >= config.min_history
    valid_price = metrics["average_price"].fillna(0.0) >= config.penny_stock_threshold
    valid_volume = metrics["average_volume"].fillna(0.0) >= config.min_average_volume
    valid_dollar_volume = metrics["average_dollar_volume"].fillna(0.0) >= config.min_average_dollar_volume

    filtered = metrics[valid_coverage & valid_history & valid_price & valid_volume & valid_dollar_volume].copy()
    if filtered.empty:
        return [], metrics

    target_count = _target_ticker_count(config)
    filtered = filtered.sort_values("average_dollar_volume", ascending=False)
    if target_count is not None:
        filtered = filtered.head(target_count)
    return list(filtered.index), metrics


def _log_quality_summary(metrics: pd.DataFrame, selected_columns: list[str], config: EngineConfig) -> None:
    if metrics.empty:
        LOGGER.warning("Data quality screen received no metrics to evaluate.")
        return

    total_count = len(metrics.index)
    selected_set = set(selected_columns)
    removed = metrics.loc[[ticker for ticker in metrics.index if ticker not in selected_set]]

    penny_removed = int((metrics["average_price"].fillna(0.0) < config.penny_stock_threshold).sum())
    low_volume_removed = int((metrics["average_volume"].fillna(0.0) < config.min_average_volume).sum())
    low_dollar_removed = int((metrics["average_dollar_volume"].fillna(0.0) < config.min_average_dollar_volume).sum())
    low_coverage_removed = int((metrics["combined_price_coverage"].fillna(0.0) < config.min_data_coverage).sum())
    short_history_removed = int((metrics["history_count"].fillna(0.0) < config.min_history).sum())

    LOGGER.info(
        "Data quality filter kept %s/%s tickers | low_coverage=%s | short_history=%s | penny=%s | low_volume=%s | low_dollar_volume=%s",
        len(selected_columns),
        total_count,
        low_coverage_removed,
        short_history_removed,
        penny_removed,
        low_volume_removed,
        low_dollar_removed,
    )
    if not removed.empty:
        sample = removed.sort_values("average_dollar_volume", ascending=True).head(5)
        LOGGER.info(
            "Sample filtered tickers: %s",
            ", ".join(
                f"{ticker}(price={sample.loc[ticker, 'average_price']:.2f}, adv={sample.loc[ticker, 'average_dollar_volume']:.0f})"
                for ticker in sample.index
            ),
        )


def download_market_data(config: EngineConfig) -> MarketData:
    resolved_tickers = resolve_tickers(config)
    batched = _download_batches(resolved_tickers, config)

    raw_open = batched["Open"].sort_index()
    raw_high = batched["High"].sort_index()
    raw_low = batched["Low"].sort_index()
    raw_close = batched["Close"].sort_index()
    raw_volume = batched["Volume"].sort_index()

    valid_columns, quality_metrics = _filter_quality_columns(
        raw_open,
        raw_high,
        raw_low,
        raw_close,
        raw_volume,
        config,
    )
    if not valid_columns:
        raise RuntimeError("Downloaded market data does not meet the minimum quality and liquidity requirements.")
    _log_quality_summary(quality_metrics, valid_columns, config)

    open_ = raw_open[valid_columns].ffill()
    high = raw_high[valid_columns].ffill()
    low = raw_low[valid_columns].ffill()
    close = raw_close[valid_columns].ffill()
    volume = raw_volume[valid_columns].ffill().fillna(0.0)

    aligned_index = open_.index
    for frame in (high, low, close, volume):
        aligned_index = aligned_index.intersection(frame.index)
    open_ = open_.reindex(aligned_index).dropna(how="all")
    high = high.reindex(aligned_index).dropna(how="all")
    low = low.reindex(aligned_index).dropna(how="all")
    close = close.reindex(aligned_index).dropna(how="all")
    volume = volume.reindex(aligned_index).fillna(0.0)

    combined_valid_rows = (
        open_.notna().all(axis=1)
        & high.notna().all(axis=1)
        & low.notna().all(axis=1)
        & close.notna().all(axis=1)
    )
    open_ = open_.loc[combined_valid_rows]
    high = high.loc[combined_valid_rows]
    low = low.loc[combined_valid_rows]
    close = close.loc[combined_valid_rows]
    volume = volume.loc[combined_valid_rows]

    if close.empty or len(close.index) < config.min_history:
        raise RuntimeError("Cleaned market data does not meet the minimum history requirement after quality filtering.")

    returns = close.pct_change(fill_method=None).replace([float("inf"), -float("inf")], 0.0).fillna(0.0)
    vwap = ((high + low + close) / 3.0).astype("float32")
    adv20 = volume.rolling(20, min_periods=20).mean()
    adv50 = volume.rolling(50, min_periods=50).mean()

    market_data = MarketData(
        close=ensure_float32(close),
        returns=ensure_float32(returns),
        volume=ensure_float32(volume),
        features={
            "open": ensure_float32(open_),
            "high": ensure_float32(high),
            "low": ensure_float32(low),
            "vwap": ensure_float32(vwap),
            "adv20": ensure_float32(adv20),
            "adv50": ensure_float32(adv50),
        },
    )
    market_data = attach_feature_library(market_data)
    if len(market_data.tickers) < config.preferred_universe_size:
        LOGGER.warning(
            "Simulator is calibrated for roughly %s-%s names, but this run only has %s tickers.",
            config.preferred_universe_size,
            config.preferred_universe_size_max,
            len(market_data.tickers),
        )
    LOGGER.info(
        "Loaded market data for %s tickers across %s rows with %s derived features.",
        len(market_data.tickers),
        len(market_data.index),
        len(market_data.features),
    )
    return market_data
