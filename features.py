"""Pure pandas/numpy feature engineering pipeline with zero lookahead bias."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass
class FeatureDataset:
    """Container separating charting/live rows from strictly labeled training rows."""

    full_df: pd.DataFrame       # Valid indicators including live tail row(s) with NaN targets
    model_df: pd.DataFrame      # Valid indicators AND non-NaN forward targets for train/val/test
    feature_cols: List[str]     # Strictly stationary, causal ML input feature columns
    horizon_bars: int
    used_sma_200: bool


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss > 0.0, 100.0)
    flat_mask = (avg_gain == 0.0) & (avg_loss == 0.0)
    rsi = rsi.mask(flat_mask, 50.0)
    # Preserve warmup NaNs
    rsi = rsi.where(avg_gain.notna() & avg_loss.notna(), np.nan)
    return rsi.clip(0.0, 100.0)


def _compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's smoothed Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def build_features(
    df: pd.DataFrame,
    is_intraday: bool,
    horizon_bars: int = 1,
) -> FeatureDataset:
    """Compute trend, momentum, volatility, and market-structure features with zero leakage."""
    if horizon_bars < 1:
        raise ValueError("horizon_bars must be >= 1.")

    out = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    o = out["Open"]
    h = out["High"]
    l = out["Low"]
    c = out["Close"]

    # ── 1. Trend Indicators (raw columns kept for charting) ─────────────────
    out["EMA_9"] = c.ewm(span=9, adjust=False, min_periods=9).mean()
    out["EMA_21"] = c.ewm(span=21, adjust=False, min_periods=21).mean()
    out["EMA_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()

    out["SMA_20"] = c.rolling(window=20, min_periods=20).mean()
    out["SMA_50"] = c.rolling(window=50, min_periods=50).mean()
    out["SMA_200"] = c.rolling(window=200, min_periods=200).mean()

    ema_12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # Stationary normalized trend features for ML
    out["EMA_9_Dist"] = (c - out["EMA_9"]) / out["EMA_9"]
    out["EMA_21_Dist"] = (c - out["EMA_21"]) / out["EMA_21"]
    out["EMA_50_Dist"] = (c - out["EMA_50"]) / out["EMA_50"]
    out["EMA_9_21_Spread"] = (out["EMA_9"] - out["EMA_21"]) / out["EMA_21"]
    out["EMA_21_50_Spread"] = (out["EMA_21"] - out["EMA_50"]) / out["EMA_50"]

    out["SMA_20_Dist"] = (c - out["SMA_20"]) / out["SMA_20"]
    out["SMA_50_Dist"] = (c - out["SMA_50"]) / out["SMA_50"]
    out["SMA_200_Dist"] = (c - out["SMA_200"]) / out["SMA_200"]

    out["MACD_Norm"] = out["MACD"] / c
    out["MACD_Signal_Norm"] = out["MACD_Signal"] / c
    out["MACD_Hist_Norm"] = out["MACD_Hist"] / c

    # ── 2. Momentum Indicators ──────────────────────────────────────────────
    out["RSI_14"] = _compute_rsi(c, period=14)
    out["ROC_5"] = c.pct_change(periods=5, fill_method=None)
    out["ROC_10"] = c.pct_change(periods=10, fill_method=None)
    out["ROC_20"] = c.pct_change(periods=20, fill_method=None)

    low_14 = l.rolling(window=14, min_periods=14).min()
    high_14 = h.rolling(window=14, min_periods=14).max()
    stoch_range = (high_14 - low_14).replace(0.0, np.nan)
    stoch_k = ((c - low_14) / stoch_range) * 100.0
    stoch_k = stoch_k.mask((high_14 - low_14) == 0.0, 50.0)
    out["Stoch_K"] = stoch_k.where(low_14.notna() & high_14.notna(), np.nan).clip(0.0, 100.0)
    out["Stoch_D"] = out["Stoch_K"].rolling(window=3, min_periods=3).mean()

    # ── 3. Volatility Indicators ────────────────────────────────────────────
    bb_mid = out["SMA_20"]
    bb_std = c.rolling(window=20, min_periods=20).std(ddof=0)
    out["BB_Mid"] = bb_mid
    out["BB_Upper"] = bb_mid + 2.0 * bb_std
    out["BB_Lower"] = bb_mid - 2.0 * bb_std

    bb_span = (out["BB_Upper"] - out["BB_Lower"]).replace(0.0, np.nan)
    bb_pctb = (c - out["BB_Lower"]) / bb_span
    out["BB_PctB"] = bb_pctb.mask((out["BB_Upper"] - out["BB_Lower"]) == 0.0, 0.5)
    out["BB_PctB"] = out["BB_PctB"].where(bb_mid.notna(), np.nan)
    out["BB_Width"] = (out["BB_Upper"] - out["BB_Lower"]) / bb_mid

    out["ATR_14"] = _compute_atr(h, l, c, period=14)
    out["ATR_Pct"] = out["ATR_14"] / c

    # ── 4. Market Structure, Returns & Lags ─────────────────────────────────
    out["Log_Return"] = np.log(c / c.shift(1))
    out["HVol_10"] = out["Log_Return"].rolling(window=10, min_periods=10).std(ddof=1)
    out["HVol_20"] = out["Log_Return"].rolling(window=20, min_periods=20).std(ddof=1)

    for lag in (1, 2, 3, 5, 10):
        out[f"Ret_Lag_{lag}"] = out["Log_Return"].shift(lag)

    out["HL_Spread_Pct"] = (h - l) / c
    bar_range = (h - l).replace(0.0, np.nan)
    close_pos = (c - l) / bar_range
    out["Close_Pos"] = close_pos.mask((h - l) == 0.0, 0.5)
    out["Body_Pct"] = (c - o) / o

    # Cyclical calendar / session encodings
    dow = out.index.dayofweek.astype(float)
    out["DOW_Sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["DOW_Cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    feature_cols: List[str] = [
        "EMA_9_Dist",
        "EMA_21_Dist",
        "EMA_50_Dist",
        "EMA_9_21_Spread",
        "EMA_21_50_Spread",
        "SMA_20_Dist",
        "SMA_50_Dist",
        "MACD_Norm",
        "MACD_Signal_Norm",
        "MACD_Hist_Norm",
        "RSI_14",
        "ROC_5",
        "ROC_10",
        "ROC_20",
        "Stoch_K",
        "Stoch_D",
        "BB_PctB",
        "BB_Width",
        "ATR_Pct",
        "HVol_10",
        "HVol_20",
        "Log_Return",
        "Ret_Lag_1",
        "Ret_Lag_2",
        "Ret_Lag_3",
        "Ret_Lag_5",
        "Ret_Lag_10",
        "HL_Spread_Pct",
        "Close_Pos",
        "Body_Pct",
        "DOW_Sin",
        "DOW_Cos",
    ]

    # Include SMA_200_Dist in ML features when enough bars exist so short 30m pulls
    # don't lose ~40% of their observations to the 200-bar warmup.
    used_sma_200 = len(out) >= 450
    if used_sma_200:
        feature_cols.insert(7, "SMA_200_Dist")

    if is_intraday:
        minutes = (out.index.hour * 60 + out.index.minute).astype(float)
        out["TOD_Sin"] = np.sin(2.0 * np.pi * minutes / 1440.0)
        out["TOD_Cos"] = np.cos(2.0 * np.pi * minutes / 1440.0)
        feature_cols.extend(["TOD_Sin", "TOD_Cos"])

    # ── 5. Strictly Forward-Shifted Targets (zero feature leakage) ──────────
    out["Target_Close"] = c.shift(-horizon_bars)
    out["Target_Return"] = np.log(out["Target_Close"] / c)
    # Keep float until NaN targets are dropped so tail NaNs remain identifiable
    out["Target_Dir"] = np.where(
        out["Target_Return"].notna(),
        (out["Target_Return"] > 0.0).astype(float),
        np.nan,
    )

    # Replace infinities cleanly before dropping feature NaNs
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)

    # full_df keeps live tail row(s) with NaN targets for live inference & charting
    full_df = out.dropna(subset=feature_cols).copy()

    # model_df drops the trailing horizon_bars rows where the future outcome is unknown
    model_df = full_df.dropna(subset=["Target_Return", "Target_Dir", "Target_Close"]).copy()
    model_df["Target_Dir"] = model_df["Target_Dir"].astype(int)

    if len(model_df) < 120:
        raise ValueError(
            f"Only {len(model_df)} usable rows remain after indicator warmup. "
            "Increase the lookback window or switch to '1h' / '1d'."
        )

    return FeatureDataset(
        full_df=full_df,
        model_df=model_df,
        feature_cols=feature_cols,
        horizon_bars=horizon_bars,
        used_sma_200=used_sma_200,
    )
