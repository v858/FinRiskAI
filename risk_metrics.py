"""Institutional quantitative risk analytics engine for FinRisk AI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class RiskReport:
    """Computed asset risk metrics and series for Plotly visualizations."""

    # Per-bar tail risk (negative return convention, e.g., -0.015 = -1.50% loss)
    var_95_hist_bar: float
    var_95_param_bar: float
    var_99_hist_bar: float
    cvar_95_bar: float

    # 1-day-equivalent VaR / CVaR (sqrt-time scaled for intraday; identical on 1d)
    var_95_hist_daily: float
    var_95_param_daily: float
    cvar_95_daily: float

    # Performance & efficiency
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown profile
    max_drawdown: float
    current_drawdown: float
    mdd_peak_ts: pd.Timestamp
    mdd_trough_ts: pd.Timestamp
    max_dd_duration_bars: int

    # Higher moments & distribution
    mean_return_bar: float
    std_return_bar: float
    skewness: float
    excess_kurtosis: float
    win_rate: float

    # Metadata & plot series
    risk_free_rate_annual: float
    annualization_factor: float
    bars_per_day: float
    rolling_window: int
    n_observations: int
    returns: pd.Series
    drawdown_series: pd.Series
    rolling_vol_series: pd.Series


def _longest_drawdown_streak(dd: pd.Series) -> int:
    max_streak = 0
    current = 0
    for val in dd.to_numpy():
        if val < 0.0:
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return max_streak


def compute_risk_metrics(
    df: pd.DataFrame,
    annualization_factor: float,
    bars_per_day: float,
    risk_free_rate_annual: float = 0.0725,
    rolling_window: int = 20,
) -> RiskReport:
    """Compute VaR, CVaR, Sharpe, Sortino, MDD, and rolling volatility from OHLCV data."""
    close = df["Close"].dropna()
    rets = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()

    if len(rets) < 20:
        raise ValueError("Insufficient return observations to compute reliable risk metrics.")

    n_obs = len(rets)
    ann_factor = max(float(annualization_factor), 1.0)
    bpd = max(float(bars_per_day), 1.0)

    mean_r = float(rets.mean())
    std_r = float(rets.std(ddof=1))

    # Compound-accurate per-bar risk-free rate matching selected frequency
    rf_annual = max(float(risk_free_rate_annual), -0.99)
    rf_bar = (1.0 + rf_annual) ** (1.0 / ann_factor) - 1.0
    excess_r = rets - rf_bar

    # Tail risk metrics (5th percentile -> 95% confidence VaR)
    var_95_hist_bar = float(np.quantile(rets.to_numpy(), 0.05))
    var_99_hist_bar = float(np.quantile(rets.to_numpy(), 0.01))
    z_95 = float(stats.norm.ppf(0.95))
    var_95_param_bar = float(mean_r - z_95 * std_r)

    tail_95 = rets[rets <= var_95_hist_bar]
    cvar_95_bar = float(tail_95.mean()) if len(tail_95) > 0 else var_95_hist_bar

    # Square-root-of-time 1-day-equivalent scaling for intraday comparability
    scale_1d = np.sqrt(bpd)
    var_95_hist_daily = float(var_95_hist_bar * scale_1d)
    var_95_param_daily = float(mean_r * bpd - z_95 * std_r * scale_1d)
    cvar_95_daily = float(cvar_95_bar * scale_1d)

    # Annualized return (arithmetic, aligned with Sharpe numerator) & volatility
    annualized_return = mean_r * ann_factor
    annualized_volatility = std_r * np.sqrt(ann_factor)

    sharpe_ratio = (
        float((excess_r.mean() / std_r) * np.sqrt(ann_factor))
        if std_r > 1e-12
        else 0.0
    )

    # Institutional Sortino: full-sample target downside deviation below rf_bar
    downside = np.minimum(excess_r.to_numpy(), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino_ratio = (
        float((excess_r.mean() / downside_dev) * np.sqrt(ann_factor))
        if downside_dev > 1e-12
        else 0.0
    )

    # Cumulative wealth & drawdown series
    cum_wealth = (1.0 + rets).cumprod()
    running_peak = cum_wealth.cummax()
    drawdown_series = (cum_wealth / running_peak) - 1.0
    total_return = float(cum_wealth.iloc[-1] - 1.0)

    max_drawdown = float(drawdown_series.min())
    current_drawdown = float(drawdown_series.iloc[-1])
    mdd_trough_ts = drawdown_series.idxmin()
    mdd_peak_ts = cum_wealth.loc[:mdd_trough_ts].idxmax()
    max_dd_duration_bars = _longest_drawdown_streak(drawdown_series)

    calmar_ratio = (
        float(annualized_return / abs(max_drawdown))
        if abs(max_drawdown) > 1e-12
        else 0.0
    )

    eff_window = max(5, min(int(rolling_window), max(5, n_obs // 4)))
    rolling_vol_series = (
        rets.rolling(window=eff_window, min_periods=eff_window).std(ddof=1)
        * np.sqrt(ann_factor)
    )

    skewness = float(stats.skew(rets.to_numpy(), bias=False)) if n_obs > 3 else 0.0
    excess_kurtosis = (
        float(stats.kurtosis(rets.to_numpy(), fisher=True, bias=False))
        if n_obs > 4
        else 0.0
    )
    win_rate = float((rets > 0.0).mean())

    return RiskReport(
        var_95_hist_bar=var_95_hist_bar,
        var_95_param_bar=var_95_param_bar,
        var_99_hist_bar=var_99_hist_bar,
        cvar_95_bar=cvar_95_bar,
        var_95_hist_daily=var_95_hist_daily,
        var_95_param_daily=var_95_param_daily,
        cvar_95_daily=cvar_95_daily,
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        calmar_ratio=calmar_ratio,
        max_drawdown=max_drawdown,
        current_drawdown=current_drawdown,
        mdd_peak_ts=mdd_peak_ts,
        mdd_trough_ts=mdd_trough_ts,
        max_dd_duration_bars=max_dd_duration_bars,
        mean_return_bar=mean_r,
        std_return_bar=std_r,
        skewness=skewness,
        excess_kurtosis=excess_kurtosis,
        win_rate=win_rate,
        risk_free_rate_annual=rf_annual,
        annualization_factor=ann_factor,
        bars_per_day=bpd,
        rolling_window=eff_window,
        n_observations=n_obs,
        returns=rets,
        drawdown_series=drawdown_series,
        rolling_vol_series=rolling_vol_series,
    )
