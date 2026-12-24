"""Data pipeline for FinRisk AI using yfinance with IST normalization and caching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

IST_TZ = "Asia/Kolkata"

# Safe lookback limits stay 1 day inside Yahoo Finance's hard intraday caps
# (60 days for 5m-90m intervals, 730 days for 1h) to avoid boundary rejections.
TIMEFRAME_CONFIG: Dict[str, Dict] = {
    "15m": {
        "yf_interval": "15m",
        "max_period": "59d",
        "default_period": "59d",
        "allowed_periods": ["15d", "30d", "59d"],
        "ttl_seconds": 120,
        "default_bars_per_day": 25.0,
        "step_minutes": 15,
        "is_intraday": True,
        "horizon_unit": "15 min",
    },
    "30m": {
        "yf_interval": "30m",
        "max_period": "59d",
        "default_period": "59d",
        "allowed_periods": ["30d", "59d"],
        "ttl_seconds": 180,
        "default_bars_per_day": 13.0,
        "step_minutes": 30,
        "is_intraday": True,
        "horizon_unit": "30 min",
    },
    "1h": {
        "yf_interval": "1h",
        "max_period": "729d",
        "default_period": "365d",
        "allowed_periods": ["90d", "180d", "365d", "729d"],
        "ttl_seconds": 300,
        "default_bars_per_day": 7.0,
        "step_minutes": 60,
        "is_intraday": True,
        "horizon_unit": "1 hour",
    },
    "1d": {
        "yf_interval": "1d",
        "max_period": "10y",
        "default_period": "5y",
        "allowed_periods": ["1y", "2y", "5y", "10y", "max"],
        "ttl_seconds": 1800,
        "default_bars_per_day": 1.0,
        "step_minutes": 1440,
        "is_intraday": False,
        "horizon_unit": "1 trading day",
    },
}

DEFAULT_TICKER = "^NSEI"

TICKER_PRESETS: Dict[str, str] = {
    "Nifty 50 (^NSEI)": "^NSEI",
    "Nifty Bank (^NSEBANK)": "^NSEBANK",
    "Reliance (RELIANCE.NS)": "RELIANCE.NS",
    "TCS (TCS.NS)": "TCS.NS",
    "HDFC Bank (HDFCBANK.NS)": "HDFCBANK.NS",
    "Infosys (INFY.NS)": "INFY.NS",
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "NVIDIA (NVDA)": "NVDA",
    "Bitcoin USD (BTC-USD)": "BTC-USD",
}


@dataclass(frozen=True)
class MarketMeta:
    ticker: str
    display_name: str
    currency_symbol: str
    is_index: bool
    is_indian: bool
    is_crypto: bool
    is_intraday: bool
    interval: str
    period: str
    bars_per_day: float
    trading_days_per_year: int
    annualization_factor: float
    timezone: str


def is_indian_ticker(ticker: str) -> bool:
    t = ticker.upper().strip()
    return t.endswith((".NS", ".BO")) or t.startswith(("^NSE", "^BSE", "^CNX", "^INDIA"))


def is_crypto_ticker(ticker: str) -> bool:
    t = ticker.upper().strip()
    return any(t.endswith(sfx) for sfx in ("-USD", "-USDT", "-INR", "-EUR", "-GBP"))


def is_index_ticker(ticker: str) -> bool:
    return ticker.strip().startswith("^")


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Safely flatten MultiIndex columns returned by yfinance."""
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        lvl0 = [str(c).strip() for c in out.columns.get_level_values(0)]
        lvl1 = [str(c).strip() for c in out.columns.get_level_values(-1)]
        ohlcv_keys = {"open", "high", "low", "close", "adj close", "volume"}
        if any(c.lower() in ohlcv_keys for c in lvl0):
            out.columns = lvl0
        elif any(c.lower() in ohlcv_keys for c in lvl1):
            out.columns = lvl1
        else:
            out.columns = ["_".join(str(x) for x in col if x) for col in out.columns]

    # Deduplicate column names if multiple tickers slipped in
    out = out.loc[:, ~out.columns.duplicated()]

    # Canonicalize casing
    rename_map = {}
    for col in out.columns:
        low = str(col).strip().lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low == "close":
            rename_map[col] = "Close"
        elif low == "adj close":
            rename_map[col] = "Adj Close"
        elif low == "volume":
            rename_map[col] = "Volume"
    out = out.rename(columns=rename_map)

    if "Close" not in out.columns and "Adj Close" in out.columns:
        out["Close"] = out["Adj Close"]
    return out


def _normalize_timezone(df: pd.DataFrame, is_intraday: bool) -> pd.DataFrame:
    """Convert index to IST (Asia/Kolkata) cleanly without shifting daily dates."""
    out = df.copy()
    idx = pd.DatetimeIndex(out.index)

    if idx.tz is None:
        if is_intraday:
            idx = idx.tz_localize("UTC").tz_convert(IST_TZ)
        else:
            idx = idx.tz_localize(IST_TZ)
    else:
        idx = idx.tz_convert(IST_TZ)

    out.index = idx
    out.index.name = "Datetime"
    return out


def _clean_ohlcv(df: pd.DataFrame, is_intraday: bool) -> pd.DataFrame:
    """Clean OHLCV data while preserving zero-volume index bars (e.g., ^NSEI)."""
    out = _flatten_columns(df)
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise ValueError(f"Yahoo Finance response missing required columns: {missing}")

    if "Volume" not in out.columns:
        out["Volume"] = 0.0

    out = out[["Open", "High", "Low", "Close", "Volume"]].copy()
    for col in out.columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = _normalize_timezone(out, is_intraday=is_intraday)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    # Drop invalid price rows (weekends, market-closed phantoms, corrupt ticks)
    out = out.dropna(subset=required)
    out = out[(out["Open"] > 0) & (out["High"] > 0) & (out["Low"] > 0) & (out["Close"] > 0)]

    # Do NOT drop Volume == 0 rows because Indian indices (^NSEI, ^NSEBANK) report 0 volume
    out["Volume"] = out["Volume"].fillna(0.0).clip(lower=0.0)

    # Repair minor high/low rounding glitches from upstream feeds
    out["High"] = np.maximum.reduce([out["High"], out["Open"], out["Close"]])
    out["Low"] = np.minimum.reduce([out["Low"], out["Open"], out["Close"]])

    return out


def _download_yfinance(ticker: str, interval: str, period: str) -> pd.DataFrame:
    """Version-safe wrapper around yf.download()."""
    kwargs = dict(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    try:
        raw = yf.download(multi_level_index=False, **kwargs)
    except TypeError:
        raw = yf.download(**kwargs)

    if raw is None or raw.empty:
        raise ValueError(
            f"No market data returned for '{ticker}' (interval={interval}, period={period}). "
            "Check the ticker symbol (use .NS for NSE, e.g., RELIANCE.NS) or try a shorter lookback."
        )
    return raw


@st.cache_data(ttl=120, show_spinner=False)
def _fetch_cached_15m(ticker: str, period: str) -> pd.DataFrame:
    return _clean_ohlcv(_download_yfinance(ticker, "15m", period), is_intraday=True)


@st.cache_data(ttl=180, show_spinner=False)
def _fetch_cached_30m(ticker: str, period: str) -> pd.DataFrame:
    return _clean_ohlcv(_download_yfinance(ticker, "30m", period), is_intraday=True)


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_cached_1h(ticker: str, period: str) -> pd.DataFrame:
    return _clean_ohlcv(_download_yfinance(ticker, "1h", period), is_intraday=True)


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_cached_1d(ticker: str, period: str) -> pd.DataFrame:
    return _clean_ohlcv(_download_yfinance(ticker, "1d", period), is_intraday=False)


_FETCHERS = {
    "15m": _fetch_cached_15m,
    "30m": _fetch_cached_30m,
    "1h": _fetch_cached_1h,
    "1d": _fetch_cached_1d,
}


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_display_info(ticker: str) -> Tuple[str, str]:
    """Best-effort cached fetch of asset name and currency symbol."""
    t = ticker.upper().strip()
    indian = is_indian_ticker(t)
    index = is_index_ticker(t)
    default_sym = "" if index else ("₹" if indian else "$")
    default_name = t

    try:
        tk = yf.Ticker(t)
        fast = tk.fast_info
        curr = None
        if fast is not None:
            curr = getattr(fast, "currency", None)
        if not index and curr:
            symbol_map = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}
            default_sym = symbol_map.get(str(curr).upper(), f"{str(curr).upper()} ")

        info = tk.info or {}
        name = info.get("shortName") or info.get("longName") or t
        default_name = str(name)
    except Exception:
        pass

    return default_name, default_sym


def _estimate_bars_per_day(df: pd.DataFrame, interval: str) -> float:
    cfg = TIMEFRAME_CONFIG[interval]
    if not cfg["is_intraday"]:
        return 1.0
    counts = df.groupby(df.index.date).size()
    if len(counts) >= 3:
        median_bars = float(counts.median())
        if median_bars >= 1.0:
            return median_bars
    return float(cfg["default_bars_per_day"])


def fetch_market_data(
    ticker: str,
    interval: str = "1h",
    period: str | None = None,
) -> Tuple[pd.DataFrame, MarketMeta]:
    """Fetch cleaned OHLCV data and inferred market metadata for a ticker."""
    clean_ticker = ticker.strip().upper()
    if not clean_ticker:
        raise ValueError("Please enter a valid Yahoo Finance ticker symbol (e.g., ^NSEI, AAPL).")

    if interval not in TIMEFRAME_CONFIG:
        raise ValueError(f"Unsupported interval '{interval}'. Choose from {list(TIMEFRAME_CONFIG.keys())}.")

    cfg = TIMEFRAME_CONFIG[interval]
    chosen_period = period or cfg["default_period"]
    if chosen_period not in cfg["allowed_periods"]:
        chosen_period = cfg["max_period"]

    fetcher = _FETCHERS[interval]
    df = fetcher(clean_ticker, chosen_period)

    if len(df) < 120:
        raise ValueError(
            f"Only {len(df)} bars returned for '{clean_ticker}' ({interval}, {chosen_period}). "
            "Try selecting a longer lookback window or switching to the '1h' or '1d' timeframe."
        )

    display_name, currency_sym = _fetch_display_info(clean_ticker)
    indian = is_indian_ticker(clean_ticker)
    crypto = is_crypto_ticker(clean_ticker)
    index = is_index_ticker(clean_ticker)

    bars_per_day = _estimate_bars_per_day(df, interval)
    trading_days = 365 if crypto else 252
    ann_factor = float(trading_days) * bars_per_day

    meta = MarketMeta(
        ticker=clean_ticker,
        display_name=display_name,
        currency_symbol=currency_sym,
        is_index=index,
        is_indian=indian,
        is_crypto=crypto,
        is_intraday=cfg["is_intraday"],
        interval=interval,
        period=chosen_period,
        bars_per_day=bars_per_day,
        trading_days_per_year=trading_days,
        annualization_factor=ann_factor,
        timezone=IST_TZ,
    )
    return df, meta


def estimate_next_timestamp(
    last_ts: pd.Timestamp,
    interval: str,
    ticker: str,
    horizon_bars: int = 1,
) -> pd.Timestamp:
    """Project future bar timestamp respecting NSE/BSE IST trading hours and weekends."""
    step_min = TIMEFRAME_CONFIG[interval]["step_minutes"]
    indian = is_indian_ticker(ticker)
    crypto = is_crypto_ticker(ticker)
    ts = pd.Timestamp(last_ts)

    if interval == "1d":
        for _ in range(horizon_bars):
            ts = ts + pd.Timedelta(days=1)
            if not crypto:
                while ts.dayofweek >= 5:
                    ts = ts + pd.Timedelta(days=1)
        return ts

    if crypto:
        return ts + pd.Timedelta(minutes=step_min * horizon_bars)

    session_start = (9, 15) if indian else (9, 30)
    session_end = (15, 30) if indian else (16, 0)

    for _ in range(horizon_bars):
        next_ts = ts + pd.Timedelta(minutes=step_min)
        end_bound = ts.replace(hour=session_end[0], minute=session_end[1], second=0, microsecond=0)
        # NSE Yahoo 30m/1h feeds emit a final partial bar starting at 15:15 IST
        if indian and interval in ("30m", "1h") and ts.hour == 14 and ts.minute == 45:
            next_ts = ts.replace(hour=15, minute=15)
        if next_ts >= end_bound or ts.dayofweek >= 5:
            nxt_day = (ts + pd.Timedelta(days=1)).replace(
                hour=session_start[0], minute=session_start[1], second=0, microsecond=0
            )
            while nxt_day.dayofweek >= 5:
                nxt_day = nxt_day + pd.Timedelta(days=1)
            ts = nxt_day
        else:
            ts = next_ts

    return ts


def format_price(value: float, meta: MarketMeta) -> str:
    """Format asset prices cleanly (index points vs rupee/dollar values)."""
    if value is None or not np.isfinite(value):
        return "N/A"
    if meta.is_index:
        return f"{value:,.2f}"
    return f"{meta.currency_symbol}{value:,.2f}"


def describe_horizon(interval: str, horizon_bars: int) -> str:
    """Human-readable forecast horizon label."""
    if horizon_bars == 1:
        return TIMEFRAME_CONFIG[interval]["horizon_unit"]
    if interval == "15m":
        total = 15 * horizon_bars
        return f"{total} min" if total < 60 else f"{total / 60:.2g} hours"
    if interval == "30m":
        total = 30 * horizon_bars
        return f"{total} min" if total < 60 else f"{total / 60:.2g} hours"
    if interval == "1h":
        return f"{horizon_bars} hours"
    return f"{horizon_bars} trading days"
