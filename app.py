"""FinRisk AI — Interactive Quantitative Forecasting & Risk Analytics Dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from data_loader import (
    DEFAULT_TICKER,
    TICKER_PRESETS,
    TIMEFRAME_CONFIG,
    MarketMeta,
    describe_horizon,
    estimate_next_timestamp,
    fetch_market_data,
    format_price,
)
from features import build_features
from models import EnsembleBundle, reblend_results, train_ensemble
from risk_metrics import RiskReport, compute_risk_metrics

st.set_page_config(
    page_title="FinRisk AI — Quantitative Analytics & Risk",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark Fintech Styling ────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .stApp {
        background-color: #090e1a;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    .kpi-card {
        background: linear-gradient(145deg, #111c33 0%, #0d1526 100%);
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 14px 16px;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 6px;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.28rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.25;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 5px;
        font-variant-numeric: tabular-nums;
    }
    .badge-bull {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.55);
        color: #34d399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        display: inline-block;
    }
    .badge-bear {
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #f87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        display: inline-block;
    }
    .badge-neutral {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.55);
        color: #fbbf24;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.05rem;
        display: inline-block;
    }
    .forecast-banner {
        background: linear-gradient(90deg, rgba(30,41,59,0.92) 0%, rgba(15,23,42,0.92) 100%);
        border: 1px solid #334155;
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 14px 18px;
        margin: 14px 0 18px 0;
        font-size: 0.94rem;
        line-height: 1.55;
    }
    .disclaimer-box {
        background: rgba(120, 53, 15, 0.18);
        border: 1px solid rgba(245, 158, 11, 0.35);
        border-radius: 10px;
        padding: 12px 16px;
        font-size: 0.80rem;
        color: #fcd34d;
        margin-top: 22px;
        line-height: 1.45;
    }
    .header-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc;
        margin-bottom: 2px;
    }
    .header-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-bottom: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fmt_ts(ts: pd.Timestamp, is_intraday: bool) -> str:
    return ts.strftime("%d %b %y %H:%M") if is_intraday else ts.strftime("%d %b %y")


def _render_kpi_card(label: str, value_html: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value_html}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _base_plotly_layout(height: int = 500) -> dict:
    return dict(
        template="plotly_dark",
        height=height,
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0b1220",
        font=dict(color="#cbd5e1", family="Inter, -apple-system, sans-serif", size=12),
        margin=dict(l=52, r=28, t=42, b=36),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )


def _build_forecast_chart(
    full_df: pd.DataFrame,
    bundle: EnsembleBundle,
    meta: MarketMeta,
    horizon_label: str,
    visible_bars: int,
    show_ema: bool,
    show_sma: bool,
    show_bb: bool,
) -> go.Figure:
    """Build synchronized Candlestick + Overlays + Forecast Cone + RSI + MACD chart."""
    slice_df = full_df.tail(visible_bars).copy()
    x_labels = [_fmt_ts(ts, meta.is_intraday) for ts in slice_df.index]

    lf = bundle.live_forecast
    future_ts = estimate_next_timestamp(
        lf.current_ts, meta.interval, meta.ticker, horizon_bars=bundle.horizon_bars
    )
    future_label = f"{_fmt_ts(future_ts, meta.is_intraday)} (Proj)"
    last_label = x_labels[-1]

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.60, 0.20, 0.20],
        subplot_titles=(
            f"{meta.ticker} Price & Projected {horizon_label} Forecast Cone",
            "RSI (14)",
            "MACD (12, 26, 9)",
        ),
    )

    # Candlesticks
    fig.add_trace(
        go.Candlestick(
            x=x_labels,
            open=slice_df["Open"],
            high=slice_df["High"],
            low=slice_df["Low"],
            close=slice_df["Close"],
            name=meta.ticker,
            increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
            decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
        ),
        row=1,
        col=1,
    )

    if show_ema:
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["EMA_9"], name="EMA 9",
                line=dict(color="#38bdf8", width=1.4),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["EMA_21"], name="EMA 21",
                line=dict(color="#f59e0b", width=1.4),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["EMA_50"], name="EMA 50",
                line=dict(color="#a78bfa", width=1.3, dash="dot"),
            ),
            row=1, col=1,
        )

    if show_sma and "SMA_200" in slice_df.columns and slice_df["SMA_200"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["SMA_200"], name="SMA 200",
                line=dict(color="#e879f9", width=1.4, dash="dash"),
            ),
            row=1, col=1,
        )

    if show_bb:
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["BB_Upper"], name="BB Upper",
                line=dict(color="rgba(148,163,184,0.45)", width=1),
                showlegend=False,
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=x_labels, y=slice_df["BB_Lower"], name="Bollinger (20,2)",
                line=dict(color="rgba(148,163,184,0.45)", width=1),
                fill="tonexty", fillcolor="rgba(148,163,184,0.08)",
            ),
            row=1, col=1,
        )

    # Forecast Cone / Shaded Range
    is_bull = lf.signal_label == "BULLISH"
    cone_stroke = "#10b981" if is_bull else "#ef4444"
    cone_fill = "rgba(16,185,129,0.22)" if is_bull else "rgba(239,68,68,0.22)"

    # Upper & lower cone boundary traces form a closed shaded wedge
    fig.add_trace(
        go.Scatter(
            x=[last_label, future_label],
            y=[lf.current_price, lf.price_upper],
            mode="lines+markers",
            line=dict(color=cone_stroke, width=1.3, dash="dot"),
            marker=dict(size=[0, 7], color=cone_stroke),
            name="Projected Upper (90th)",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[last_label, future_label],
            y=[lf.current_price, lf.price_lower],
            mode="lines+markers",
            line=dict(color=cone_stroke, width=1.3, dash="dot"),
            marker=dict(size=[0, 7], color=cone_stroke),
            fill="tonexty",
            fillcolor=cone_fill,
            name="Projected Range (10th–90th)",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[last_label, future_label],
            y=[lf.current_price, lf.price_mid],
            mode="lines+markers",
            line=dict(color="#f8fafc", width=2.2, dash="dash"),
            marker=dict(size=[5, 9], color=["#94a3b8", cone_stroke], symbol=["circle", "diamond"]),
            name=f"Point Est. ({format_price(lf.price_mid, meta)})",
        ),
        row=1, col=1,
    )

    fig.add_annotation(
        x=future_label,
        y=lf.price_upper,
        text=f"Upper: {format_price(lf.price_upper, meta)}",
        showarrow=False,
        yshift=14,
        font=dict(color=cone_stroke, size=10),
        row=1, col=1,
    )
    fig.add_annotation(
        x=future_label,
        y=lf.price_lower,
        text=f"Lower: {format_price(lf.price_lower, meta)}",
        showarrow=False,
        yshift=-14,
        font=dict(color=cone_stroke, size=10),
        row=1, col=1,
    )

    # Row 2: RSI
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=slice_df["RSI_14"], name="RSI (14)",
            line=dict(color="#38bdf8", width=1.6),
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239,68,68,0.55)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(16,185,129,0.55)", row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

    # Row 3: MACD
    hist_colors = ["#10b981" if v >= 0 else "#ef4444" for v in slice_df["MACD_Hist"]]
    fig.add_trace(
        go.Bar(
            x=x_labels, y=slice_df["MACD_Hist"], name="MACD Hist",
            marker_color=hist_colors, opacity=0.72, showlegend=False,
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=slice_df["MACD"], name="MACD",
            line=dict(color="#38bdf8", width=1.4), showlegend=False,
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=slice_df["MACD_Signal"], name="Signal",
            line=dict(color="#f59e0b", width=1.3), showlegend=False,
        ),
        row=3, col=1,
    )

    fig.update_layout(**_base_plotly_layout(height=740))
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_xaxes(
        type="category",
        nticks=10,
        showgrid=True,
        gridcolor="rgba(51,65,85,0.28)",
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(51,65,85,0.28)")
    return fig


def _build_return_dist_chart(risk: RiskReport) -> go.Figure:
    r_pct = risk.returns.to_numpy() * 100.0
    var_h = risk.var_95_hist_bar * 100.0
    var_p = risk.var_95_param_bar * 100.0
    cvar_h = risk.cvar_95_bar * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=r_pct,
            nbinsx=60,
            histnorm="probability density",
            name="Observed Returns",
            marker_color="rgba(56, 189, 248, 0.55)",
            marker_line_color="rgba(56, 189, 248, 0.85)",
            marker_line_width=0.6,
        )
    )

    # Normal PDF overlay
    mu, sigma = risk.mean_return_bar * 100.0, risk.std_return_bar * 100.0
    if sigma > 1e-8:
        xs = np.linspace(r_pct.min(), r_pct.max(), 250)
        ys = stats.norm.pdf(xs, loc=mu, scale=sigma)
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines", name="Normal Fit",
                line=dict(color="#e2e8f0", width=1.8, dash="dash"),
            )
        )

    # Shade CVaR tail
    fig.add_vrect(
        x0=float(r_pct.min()), x1=var_h,
        fillcolor="rgba(239,68,68,0.16)", line_width=0,
    )
    fig.add_vline(
        x=var_h, line_color="#ef4444", line_width=2.0, line_dash="dash",
        annotation_text=f"Hist VaR 95%: {var_h:.2f}%",
        annotation_position="top left",
        annotation_font_color="#f87171",
    )
    fig.add_vline(
        x=var_p, line_color="#f59e0b", line_width=1.8, line_dash="dot",
        annotation_text=f"Param VaR 95%: {var_p:.2f}%",
        annotation_position="bottom left",
        annotation_font_color="#fbbf24",
    )
    fig.add_vline(
        x=cvar_h, line_color="#be123c", line_width=1.6, line_dash="solid",
        annotation_text=f"CVaR: {cvar_h:.2f}%",
        annotation_position="top right",
        annotation_font_color="#fda4af",
    )

    fig.update_layout(
        **_base_plotly_layout(height=400),
        title="Return Distribution & Tail Risk Cutoffs (Per Bar %)",
        xaxis_title="Bar Return (%)",
        yaxis_title="Density",
    )
    return fig


def _build_drawdown_chart(risk: RiskReport) -> go.Figure:
    dd_pct = risk.drawdown_series * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd_pct.index,
            y=dd_pct,
            mode="lines",
            name="Drawdown (%)",
            line=dict(color="#ef4444", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(239,68,68,0.20)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[risk.mdd_trough_ts],
            y=[risk.max_drawdown * 100.0],
            mode="markers+text",
            name="Max Drawdown",
            marker=dict(color="#fbbf24", size=9, symbol="diamond"),
            text=[f"MDD: {risk.max_drawdown * 100.0:.2f}%"],
            textposition="bottom center",
            textfont=dict(color="#fbbf24", size=11),
        )
    )
    fig.update_layout(
        **_base_plotly_layout(height=400),
        title="Underwater Drawdown Curve",
        xaxis_title="Time (IST)",
        yaxis_title="Drawdown (%)",
    )
    return fig


def _build_rolling_vol_chart(risk: RiskReport) -> go.Figure:
    rv = risk.rolling_vol_series.dropna() * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rv.index, y=rv, mode="lines",
            name=f"Rolling Vol ({risk.rolling_window}-bar, Ann.)",
            line=dict(color="#a78bfa", width=1.8),
            fill="tozeroy", fillcolor="rgba(167,139,250,0.14)",
        )
    )
    fig.add_hline(
        y=risk.annualized_volatility * 100.0,
        line_dash="dash", line_color="#94a3b8",
        annotation_text=f"Full-Sample Ann. Vol: {risk.annualized_volatility * 100.0:.2f}%",
        annotation_font_color="#cbd5e1",
    )
    fig.update_layout(
        **_base_plotly_layout(height=320),
        title="Annualized Rolling Historical Volatility",
        xaxis_title="Time (IST)",
        yaxis_title="Annualized Volatility (%)",
    )
    return fig


def _build_local_xai_chart(local_df: pd.DataFrame, method: str) -> go.Figure:
    top10 = local_df.head(10).iloc[::-1]
    colors = ["#10b981" if v >= 0 else "#ef4444" for v in top10["Contribution"]]
    fig = go.Figure(
        go.Bar(
            x=top10["Contribution"],
            y=top10["Feature"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.4f}" for v in top10["Contribution"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Impact: %{x:+.4f}<br>Raw Value: %{customdata:.4f}<extra></extra>",
            customdata=top10["Current_Value"],
        )
    )
    fig.add_vline(x=0.0, line_color="#64748b", line_width=1.2)
    fig.update_layout(
        **_base_plotly_layout(height=420),
        title=f"Current Bar Drivers — Top 10 ({method})",
        xaxis_title="Contribution (+ Bullish / − Bearish)",
        yaxis_title="",
    )
    return fig


def _build_global_xai_chart(global_df: pd.DataFrame, method: str) -> go.Figure:
    top10 = global_df.head(10).iloc[::-1]
    fig = go.Figure(
        go.Bar(
            x=top10["Mean_Abs_Importance"],
            y=top10["Feature"],
            orientation="h",
            marker_color="#38bdf8",
            text=[f"{v:.4f}" for v in top10["Mean_Abs_Importance"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_base_plotly_layout(height=420),
        title=f"Global Top 10 Indicators ({method})",
        xaxis_title="Mean Absolute Impact / Gain",
        yaxis_title="",
    )
    return fig


def _build_actual_vs_pred_chart(bundle: EnsembleBundle, meta: MarketMeta) -> go.Figure:
    eval_df = bundle.test_eval_df
    x_labels = [_fmt_ts(ts, meta.is_intraday) for ts in eval_df.index]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=eval_df["Pred_High"], name="Pred Upper (90th)",
            line=dict(color="rgba(56,189,248,0.28)", width=1),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=eval_df["Pred_Low"],
            name=f"80% Band (Coverage: {bundle.interval_coverage_80 * 100:.1f}%)",
            line=dict(color="rgba(56,189,248,0.28)", width=1),
            fill="tonexty", fillcolor="rgba(56,189,248,0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=eval_df["Actual_Close"], name="Actual Horizon Price",
            line=dict(color="#10b981", width=1.9),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_labels, y=eval_df["Pred_Mid"], name="Ensemble Projected Price",
            line=dict(color="#f59e0b", width=1.6, dash="dash"),
        )
    )
    fig.update_layout(
        **_base_plotly_layout(height=410),
        title=f"Chronological Out-of-Sample Test Set — Actual vs. Predicted ({bundle.n_test} bars)",
        xaxis_title="Forecast Base Bar (IST)",
        yaxis_title="Price / Index Points",
    )
    fig.update_xaxes(type="category", nticks=10)
    return fig


def _build_confusion_matrix_chart(cm: np.ndarray) -> go.Figure:
    total = max(int(cm.sum()), 1)
    text_mat = [
        [f"{cm[r, c]}<br>({cm[r, c] / total * 100:.1f}%)" for c in range(2)]
        for r in range(2)
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Pred Bearish", "Pred Bullish"],
            y=["Actual Bearish", "Actual Bullish"],
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=14, color="#f8fafc"),
            colorscale=[[0, "#0f172a"], [0.5, "#1d4ed8"], [1, "#10b981"]],
            showscale=False,
        )
    )
    fig.update_layout(
        **_base_plotly_layout(height=340),
        title="Directional Confusion Matrix (Test Set)",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
    )
    return fig


# ── Sidebar Controls ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ FinRisk AI Controls")

    preset_label = st.selectbox(
        "Quick Ticker Preset",
        options=list(TICKER_PRESETS.keys()) + ["Custom Ticker"],
        index=0,
    )
    if preset_label == "Custom Ticker":
        selected_ticker = st.text_input(
            "Yahoo Finance Ticker",
            value=DEFAULT_TICKER,
            help="Examples: ^NSEI, ^NSEBANK, RELIANCE.NS, TCS.NS, AAPL, MSFT, BTC-USD",
        ).strip().upper()
    else:
        selected_ticker = TICKER_PRESETS[preset_label]

    interval = st.selectbox(
        "Prediction Timeframe / Bar Interval",
        options=list(TIMEFRAME_CONFIG.keys()),
        index=2,  # Default 1h (~365d -> ~2,500 rich bars)
        help="15m/30m capped at 59d; 1h capped at 729d; 1d supports multi-year history.",
    )
    tf_cfg = TIMEFRAME_CONFIG[interval]

    period = st.selectbox(
        "Historical Lookback Window",
        options=tf_cfg["allowed_periods"],
        index=tf_cfg["allowed_periods"].index(tf_cfg["default_period"]),
    )

    horizon_bars = st.slider(
        "Forecast Horizon (bars ahead)",
        min_value=1,
        max_value=4,
        value=1,
        help="1 bar = exact selected timeframe (e.g., 1h ahead on 1h bars).",
    )
    horizon_label = describe_horizon(interval, horizon_bars)
    st.caption(f"Target Horizon: **{horizon_label}** ahead")

    st.markdown("---")
    st.markdown("### 🧠 Ensemble & Model Settings")

    xgb_weight_pct = st.slider(
        "XGBoost Ensemble Weight (%)",
        min_value=0,
        max_value=100,
        value=60,
        step=5,
        help="Remaining weight is assigned to the PyTorch LSTM. Adjusts live without retraining.",
    )
    xgb_weight = xgb_weight_pct / 100.0
    st.caption(f"Active Blend: **{xgb_weight_pct}% XGBoost / {100 - xgb_weight_pct}% LSTM**")

    seq_len = st.slider("LSTM Lookback Window (bars)", min_value=20, max_value=60, value=30, step=5)
    lstm_epochs = st.slider("LSTM Max Epochs", min_value=10, max_value=40, value=20, step=5)

    st.markdown("---")
    st.markdown("### 🛡️ Risk Parameters")
    rf_rate_pct = st.number_input(
        "Annual Risk-Free Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=7.25,
        step=0.05,
        help="Defaults to 7.25% (India 10Y G-Sec yield as of Dec 24, 2026). Adjust to 6.80% or a US Treasury yield for US tickers.",
    )

    retrain_clicked = st.button(
        "🔄 Train / Retrain Ensemble",
        type="primary",
        width="stretch",
    )

# ── Header ──────────────────────────────────────────────────────────────────
st.markdown('<div class="header-title">📊 FinRisk AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="header-sub">'
    "Short-Term Probabilistic Forecasting (XGBoost Quantile + PyTorch LSTM) · "
    "Institutional Risk Analytics · Explainable AI"
    "</div>",
    unsafe_allow_html=True,
)

# ── Pipeline Execution & Session State Caching ──────────────────────────────
train_key = (selected_ticker, interval, period, horizon_bars, seq_len, lstm_epochs)
need_train = (
    retrain_clicked
    or "train_key" not in st.session_state
    or st.session_state["train_key"] != train_key
)

if need_train:
    try:
        with st.spinner(f"Fetching {selected_ticker} ({interval}, {period}) and training ensemble..."):
            if retrain_clicked:
                st.cache_data.clear()
            raw_df, meta = fetch_market_data(selected_ticker, interval=interval, period=period)
            dataset = build_features(raw_df, is_intraday=meta.is_intraday, horizon_bars=horizon_bars)
            bundle = train_ensemble(
                dataset=dataset,
                xgb_weight=xgb_weight,
                seq_len=seq_len,
                lstm_epochs=lstm_epochs,
            )

        st.session_state["train_key"] = train_key
        st.session_state["raw_df"] = raw_df
        st.session_state["meta"] = meta
        st.session_state["dataset"] = dataset
        st.session_state["bundle"] = bundle
    except Exception as exc:
        st.error(f"**Pipeline Error:** {exc}")
        st.info(
            "Tip: Verify the ticker symbol (NSE stocks require `.NS`, e.g., `RELIANCE.NS`, "
            "indices start with `^`, e.g., `^NSEI`) and ensure sufficient lookback bars are available."
        )
        st.stop()

raw_df: pd.DataFrame = st.session_state["raw_df"]
meta: MarketMeta = st.session_state["meta"]
dataset = st.session_state["dataset"]
bundle: EnsembleBundle = st.session_state["bundle"]

# Instant re-blending when only the weight slider moves
if abs(bundle.xgb_weight - xgb_weight) > 1e-6:
    bundle = reblend_results(bundle, xgb_weight=xgb_weight)
    st.session_state["bundle"] = bundle

# Instant risk recalculation when risk-free rate changes
try:
    risk: RiskReport = compute_risk_metrics(
        raw_df,
        annualization_factor=meta.annualization_factor,
        bars_per_day=meta.bars_per_day,
        risk_free_rate_annual=rf_rate_pct / 100.0,
    )
except Exception as exc:
    st.error(f"**Risk Calculation Error:** {exc}")
    st.stop()

# ── Top KPI Row ─────────────────────────────────────────────────────────────
lf = bundle.live_forecast
last_close = float(raw_df["Close"].iloc[-1])
prev_close = float(raw_df["Close"].iloc[-2]) if len(raw_df) >= 2 else last_close
last_chg = last_close - prev_close
last_chg_pct = (last_chg / prev_close) * 100.0 if prev_close > 0 else 0.0
chg_color = "#34d399" if last_chg >= 0 else "#f87171"

if lf.conviction_note.startswith("Low"):
    badge_cls = "badge-neutral"
elif lf.signal_label == "BULLISH":
    badge_cls = "badge-bull"
else:
    badge_cls = "badge-bear"

k1, k2, k3, k4, k5, k6 = st.columns(6)
with k1:
    _render_kpi_card(
        f"{meta.ticker} Price",
        format_price(last_close, meta),
        f'<span style="color:{chg_color}">{last_chg:+,.2f} ({last_chg_pct:+.2f}%)</span> · {_fmt_ts(lf.current_ts, meta.is_intraday)}',
    )
with k2:
    _render_kpi_card(
        f"Signal ({horizon_label})",
        f'<span class="{badge_cls}">{lf.signal_label} {lf.confidence_pct:.1f}%</span>',
        f"{lf.conviction_note} · {'Calibrated' if lf.calibration_applied else 'Raw Blend'}",
    )
with k3:
    _render_kpi_card(
        f"Projected Range ({horizon_label})",
        f"{format_price(lf.price_lower, meta)} – {format_price(lf.price_upper, meta)}",
        f"Point Est.: {format_price(lf.price_mid, meta)} ({(np.exp(lf.expected_return)-1)*100:+.2f}%)",
    )
with k4:
    var_sub = (
        f"1-Day Eq.: {risk.var_95_hist_daily*100:.2f}% · CVaR: {risk.cvar_95_bar*100:.2f}%"
        if meta.is_intraday
        else f"Param: {risk.var_95_param_bar*100:.2f}% · CVaR: {risk.cvar_95_bar*100:.2f}%"
    )
    _render_kpi_card(
        f"VaR 95% ({interval} bar)",
        f'<span style="color:#f87171">{risk.var_95_hist_bar*100:.2f}%</span>',
        var_sub,
    )
with k5:
    _render_kpi_card(
        "Sharpe Ratio (Ann.)",
        f"{risk.sharpe_ratio:.2f}",
        f"Sortino: {risk.sortino_ratio:.2f} · Rf: {rf_rate_pct:.2f}%",
    )
with k6:
    _render_kpi_card(
        "Max Drawdown",
        f'<span style="color:#f87171">{risk.max_drawdown*100:.2f}%</span>',
        f"Current DD: {risk.current_drawdown*100:.2f}% · {risk.max_dd_duration_bars} bars",
    )

# ── Plain-English Forecast Banner & Validation Strip ────────────────────────
auc_txt = f"{bundle.ensemble_roc_auc:.3f}" if np.isfinite(bundle.ensemble_roc_auc) else "N/A"
dir_word = "Bullish" if lf.signal_label == "BULLISH" else "Bearish"
st.markdown(
    f"""
    <div class="forecast-banner">
        <strong>Short-Term Forecast ({meta.display_name} · {horizon_label} horizon):</strong>
        Model projects <strong>{lf.confidence_pct:.1f}% likely {dir_word}</strong>
        (P(Up) = {lf.prob_bullish*100:.1f}%).
        Projected {meta.ticker} range after {horizon_label}:
        <strong>{format_price(lf.price_lower, meta)} – {format_price(lf.price_upper, meta)}</strong>
        (point estimate: <strong>{format_price(lf.price_mid, meta)}</strong>).<br/>
        <span style="color:#94a3b8; font-size:0.84rem;">
            <strong>Chronological Test Validation ({bundle.n_test} bars):</strong>
            Dir Accuracy: <strong>{bundle.ensemble_dir_accuracy*100:.1f}%</strong> &nbsp;|&nbsp;
            ROC-AUC: <strong>{auc_txt}</strong> &nbsp;|&nbsp;
            Price MAE: <strong>{format_price(bundle.ensemble_price_mae, meta)}</strong> &nbsp;|&nbsp;
            Price RMSE: <strong>{format_price(bundle.ensemble_price_rmse, meta)}</strong> &nbsp;|&nbsp;
            80% Range Coverage: <strong>{bundle.interval_coverage_80*100:.1f}%</strong> &nbsp;|&nbsp;
            <em>Forecasts are probabilistic estimates under historical volatility and do not guarantee future returns.</em>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

if not bundle.lstm_available:
    st.warning(f"LSTM Note: {bundle.lstm_status_note}")
if not dataset.used_sma_200:
    st.info("Note: `SMA_200_Dist` was omitted from ML inputs for this compact lookback to preserve training rows.")

# ── Interactive Tabs ────────────────────────────────────────────────────────
tab_forecast, tab_risk, tab_xai = st.tabs(
    [
        "📈 Live Forecast & Charting",
        "🛡️ Risk Analytics",
        "🔍 Explainable AI & Model Performance",
    ]
)

with tab_forecast:
    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([1.4, 1, 1, 1])
    with c_ctrl1:
        max_vis = len(dataset.full_df)
        vis_options = [v for v in (60, 120, 200, 350) if v < max_vis] + [max_vis]
        default_vis = 120 if 120 in vis_options else vis_options[-1]
        visible_bars = st.selectbox(
            "Visible Bars",
            options=vis_options,
            index=vis_options.index(default_vis),
            format_func=lambda x: f"Last {x} bars" if x < max_vis else f"All ({x} bars)",
        )
    with c_ctrl2:
        show_ema = st.checkbox("EMA (9 / 21 / 50)", value=True)
    with c_ctrl3:
        show_bb = st.checkbox("Bollinger Bands (20, 2)", value=True)
    with c_ctrl4:
        show_sma = st.checkbox("SMA 200", value=False)

    st.plotly_chart(
        _build_forecast_chart(
            full_df=dataset.full_df,
            bundle=bundle,
            meta=meta,
            horizon_label=horizon_label,
            visible_bars=visible_bars,
            show_ema=show_ema,
            show_sma=show_sma,
            show_bb=show_bb,
        ),
        width="stretch",
    )

    st.markdown("#### Component Forecast Breakdown")
    eff_w_xgb = bundle.xgb_weight
    eff_w_lstm = 1.0 - eff_w_xgb if bundle.lstm_available else 0.0
    comp_rows = [
        {
            "Component": "XGBoost Classifier + Quantiles (0.10 / 0.50 / 0.90)",
            "Weight": f"{eff_w_xgb*100:.0f}%",
            "P(Bullish)": f"{lf.xgb_prob_bullish*100:.1f}%",
            "Point Estimate": format_price(lf.xgb_q50_price, meta),
            "Projected Range": f"{format_price(lf.xgb_q10_price, meta)} – {format_price(lf.xgb_q90_price, meta)}",
        },
        {
            "Component": f"PyTorch LSTM ({bundle.seq_len}-bar seq, {bundle.device_used.upper()})",
            "Weight": f"{eff_w_lstm*100:.0f}%",
            "P(Bullish)": f"{lf.lstm_prob_bullish*100:.1f}%" if lf.lstm_prob_bullish is not None else "N/A",
            "Point Estimate": format_price(lf.lstm_price_mid, meta) if lf.lstm_price_mid is not None else "N/A",
            "Projected Range": "Point forecast (spread via XGB quantiles + disagreement pad)",
        },
        {
            "Component": "Final Ensemble (Calibrated)" if lf.calibration_applied else "Final Ensemble (Raw Blend)",
            "Weight": "100%",
            "P(Bullish)": f"{lf.prob_bullish*100:.1f}% (raw: {lf.prob_bullish_raw*100:.1f}%)",
            "Point Estimate": format_price(lf.price_mid, meta),
            "Projected Range": f"{format_price(lf.price_lower, meta)} – {format_price(lf.price_upper, meta)}",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")

with tab_risk:
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.plotly_chart(_build_return_dist_chart(risk), width="stretch")
    with r_col2:
        st.plotly_chart(_build_drawdown_chart(risk), width="stretch")

    st.plotly_chart(_build_rolling_vol_chart(risk), width="stretch")

    st.markdown("#### Institutional Risk Summary Table")
    risk_rows = [
        ("Historical VaR (95%, per bar)", f"{risk.var_95_hist_bar*100:.3f}%", "5th percentile of empirical bar returns"),
        ("Parametric VaR (95%, per bar)", f"{risk.var_95_param_bar*100:.3f}%", "Variance-covariance Gaussian assumption"),
        ("Conditional VaR / ES (95%, per bar)", f"{risk.cvar_95_bar*100:.3f}%", "Expected return conditional on breach ≤ VaR 95%"),
        ("Historical VaR (99%, per bar)", f"{risk.var_99_hist_bar*100:.3f}%", "Extreme tail 1st percentile loss"),
        ("1-Day Scaled Hist. VaR (95%)", f"{risk.var_95_hist_daily*100:.3f}%", f"Scaled by √{risk.bars_per_day:.0f} bars/day"),
        ("1-Day Scaled CVaR (95%)", f"{risk.cvar_95_daily*100:.3f}%", "Daily-equivalent tail shortfall"),
        ("Total Return (Lookback)", f"{risk.total_return*100:+.2f}%", f"Across {risk.n_observations:,} bar returns"),
        ("Annualized Return (Arith.)", f"{risk.annualized_return*100:+.2f}%", f"Annualization factor: {risk.annualization_factor:,.0f} bars/yr"),
        ("Annualized Volatility", f"{risk.annualized_volatility*100:.2f}%", "Sample std dev scaled by √annualization"),
        ("Sharpe Ratio (Annualized)", f"{risk.sharpe_ratio:.2f}", f"Compounded Rf = {risk.risk_free_rate_annual*100:.2f}% p.a."),
        ("Sortino Ratio (Annualized)", f"{risk.sortino_ratio:.2f}", "Full-sample target downside deviation below Rf"),
        ("Calmar Ratio", f"{risk.calmar_ratio:.2f}", "Annualized return / |Max Drawdown|"),
        ("Maximum Drawdown (MDD)", f"{risk.max_drawdown*100:.2f}%", f"{_fmt_ts(risk.mdd_peak_ts, meta.is_intraday)} → {_fmt_ts(risk.mdd_trough_ts, meta.is_intraday)}"),
        ("Current Drawdown", f"{risk.current_drawdown*100:.2f}%", f"Max underwater streak: {risk.max_dd_duration_bars} bars"),
        ("Skewness / Excess Kurtosis", f"{risk.skewness:+.2f} / {risk.excess_kurtosis:+.2f}", "Negative skew / >0 kurtosis = fat left tails"),
        ("Positive Bar Win Rate", f"{risk.win_rate*100:.1f}%", "Share of bars with strictly positive return"),
    ]
    st.dataframe(
        pd.DataFrame(risk_rows, columns=["Metric", "Value", "Methodology / Notes"]),
        hide_index=True,
        width="stretch",
    )

with tab_xai:
    x_col1, x_col2 = st.columns(2)
    with x_col1:
        st.plotly_chart(_build_local_xai_chart(bundle.local_xai_df, bundle.xai_method), width="stretch")
    with x_col2:
        st.plotly_chart(_build_global_xai_chart(bundle.global_xai_df, bundle.xai_method), width="stretch")

    st.plotly_chart(_build_actual_vs_pred_chart(bundle, meta), width="stretch")

    m_col1, m_col2 = st.columns([1.0, 1.8])
    with m_col1:
        st.plotly_chart(_build_confusion_matrix_chart(bundle.confusion_mat), width="stretch")
    with m_col2:
        st.markdown("#### Chronological Test Set Benchmark")
        mt = bundle.metrics_table.copy()
        fmt_mt = mt.copy()
        fmt_mt["Dir Accuracy"] = mt["Dir Accuracy"].map(lambda v: f"{v*100:.1f}%")
        fmt_mt["ROC-AUC"] = mt["ROC-AUC"].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "N/A")
        fmt_mt["Precision"] = mt["Precision"].map(lambda v: f"{v:.3f}")
        fmt_mt["Recall"] = mt["Recall"].map(lambda v: f"{v:.3f}")
        fmt_mt["F1"] = mt["F1"].map(lambda v: f"{v:.3f}")
        fmt_mt["Brier Score"] = mt["Brier Score"].map(lambda v: f"{v:.4f}")
        fmt_mt["Price MAE"] = mt["Price MAE"].map(lambda v: format_price(v, meta))
        fmt_mt["Price RMSE"] = mt["Price RMSE"].map(lambda v: format_price(v, meta))
        fmt_mt["Ret RMSE (%)"] = mt["Ret RMSE (%)"].map(lambda v: f"{v:.3f}%")
        st.dataframe(fmt_mt, hide_index=True, width="stretch")

        pin = bundle.metrics_table.attrs.get("pinball_losses", {})
        if pin:
            st.caption(
                f"Quantile Pinball Loss (Log-Return) — Q10: **{pin['q10']:.5f}** · "
                f"Q50: **{pin['q50']:.5f}** · Q90: **{pin['q90']:.5f}**"
            )
        st.caption(
            f"**Purged Chronological Splits** (gap = {bundle.horizon_bars} bar(s)): "
            f"Train Fit ({bundle.n_fit}): `{bundle.split_dates['fit']}` · "
            f"Val/Calib ({bundle.n_val}): `{bundle.split_dates['val']}` · "
            f"Test ({bundle.n_test}): `{bundle.split_dates['test']}`"
        )

# ── Disclaimer ──────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="disclaimer-box">
        <strong>⚠️ Educational &amp; Quantitative Research Disclaimer:</strong>
        FinRisk AI outputs are <strong>probabilistic statistical estimates</strong> derived from historical
        OHLCV data via Yahoo Finance (delayed/adjusted feed, which is not intended for live order execution).
        They do <strong>not</strong> constitute financial, investment, or trading advice. Financial markets
        exhibit regime shifts, gap risk (overnight news, RBI/Fed announcements, earnings), fat-tailed shocks,
        slippage, and transaction costs that are not modeled here. Past validation accuracy does not guarantee
        future performance. Always consult a SEBI/registered financial advisor before making investment decisions.
    </div>
    """,
    unsafe_allow_html=True,
)
