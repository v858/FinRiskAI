"""Hybrid XGBoost + PyTorch LSTM ensemble with chronological validation & XAI."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from features import FeatureDataset

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import shap

    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ── PyTorch Dual-Head LSTM ──────────────────────────────────────────────────
if TORCH_AVAILABLE:

    class FinancialLSTM(nn.Module):
        """2-layer LSTM predicting direction logit and standardized horizon return."""

        def __init__(
            self,
            n_features: int,
            hidden_size: int = 48,
            num_layers: int = 2,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=n_features,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.norm = nn.LayerNorm(hidden_size)
            self.drop = nn.Dropout(0.20)
            self.dir_head = nn.Linear(hidden_size, 1)
            self.ret_head = nn.Linear(hidden_size, 1)

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            out, _ = self.lstm(x)
            h_last = self.drop(self.norm(out[:, -1, :]))
            return self.dir_head(h_last).squeeze(-1), self.ret_head(h_last).squeeze(-1)


@dataclass
class LiveForecast:
    """Single-horizon probabilistic forecast for the most recent bar."""

    current_ts: pd.Timestamp
    current_price: float
    prob_bullish: float
    prob_bullish_raw: float
    signal_label: str            # "BULLISH" or "BEARISH"
    conviction_note: str         # "High Conviction" / "Moderate" / "Low Conviction (Neutral Zone)"
    confidence_pct: float        # e.g., 71.4 meaning 71.4% likely Bullish (or Bearish)
    expected_return: float       # Blended point log-return
    lower_return: float
    upper_return: float
    price_lower: float
    price_mid: float
    price_upper: float
    xgb_prob_bullish: float
    xgb_q10_price: float
    xgb_q50_price: float
    xgb_q90_price: float
    lstm_prob_bullish: Optional[float]
    lstm_price_mid: Optional[float]
    calibration_applied: bool


@dataclass
class EnsembleBundle:
    """Full trained artifact enabling instant weight re-blending without retraining."""

    feature_cols: List[str]
    horizon_bars: int
    seq_len: int
    xgb_weight: float
    lstm_available: bool
    lstm_status_note: str
    device_used: str
    xai_method: str

    # Split metadata
    n_fit: int
    n_val: int
    n_test: int
    split_dates: Dict[str, str]

    # Raw validation & test predictions (aligned 1-to-1 across both models)
    val_y_dir: np.ndarray
    test_timestamps: pd.DatetimeIndex
    test_base_close: np.ndarray
    test_actual_close: np.ndarray
    test_y_ret: np.ndarray
    test_y_dir: np.ndarray

    xgb_val_prob: np.ndarray
    xgb_test_prob: np.ndarray
    xgb_test_q10: np.ndarray
    xgb_test_q50: np.ndarray
    xgb_test_q90: np.ndarray

    lstm_val_prob: Optional[np.ndarray]
    lstm_test_prob: Optional[np.ndarray]
    lstm_test_ret: Optional[np.ndarray]

    # Live raw model outputs
    current_ts: pd.Timestamp
    current_price: float
    xgb_live_prob: float
    xgb_live_q10: float
    xgb_live_q50: float
    xgb_live_q90: float
    lstm_live_prob: Optional[float]
    lstm_live_ret: Optional[float]

    # Explainability tables
    local_xai_df: pd.DataFrame
    global_xai_df: pd.DataFrame

    # Computed blended artifacts (refreshed instantaneously by reblend_results)
    live_forecast: LiveForecast
    metrics_table: pd.DataFrame
    test_eval_df: pd.DataFrame
    confusion_mat: np.ndarray
    ensemble_dir_accuracy: float
    ensemble_roc_auc: float
    ensemble_price_mae: float
    ensemble_price_rmse: float
    ensemble_ret_mae: float
    ensemble_ret_rmse: float
    interval_coverage_80: float


def _build_windows(X_scaled: np.ndarray, indices: np.ndarray, seq_len: int) -> np.ndarray:
    """Build causal lookback windows ending at each index in `indices`."""
    return np.stack([X_scaled[i - seq_len + 1 : i + 1] for i in indices], axis=0).astype(
        np.float32
    )


def _safe_logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def _calibrate_probabilities(
    p_val: np.ndarray,
    y_val: np.ndarray,
    p_test: np.ndarray,
    p_live: float,
) -> Tuple[np.ndarray, float, bool]:
    """Chronological Platt scaling fit solely on validation logits (never test)."""
    if len(y_val) < 20 or len(np.unique(y_val)) < 2:
        return np.clip(p_test, 0.01, 0.99), float(np.clip(p_live, 0.01, 0.99)), False

    try:
        x_val_l = _safe_logit(p_val).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, solver="lbfgs")
        lr.fit(x_val_l, y_val)
        slope = float(lr.coef_[0][0])
        # Reject degenerate/inverted calibration slopes to avoid flipping signal polarity
        if not np.isfinite(slope) or slope <= 0.05:
            return np.clip(p_test, 0.01, 0.99), float(np.clip(p_live, 0.01, 0.99)), False

        test_cal = lr.predict_proba(_safe_logit(p_test).reshape(-1, 1))[:, 1]
        live_cal = float(lr.predict_proba(_safe_logit(np.array([p_live])).reshape(-1, 1))[0, 1])
        return (
            np.clip(test_cal, 0.01, 0.99),
            float(np.clip(live_cal, 0.01, 0.99)),
            True,
        )
    except Exception:
        return np.clip(p_test, 0.01, 0.99), float(np.clip(p_live, 0.01, 0.99)), False


def _select_device() -> str:
    if not TORCH_AVAILABLE:
        return "unavailable"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _train_lstm(
    X_all_scaled: np.ndarray,
    y_ret_all: np.ndarray,
    y_dir_all: np.ndarray,
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    live_idx: int,
    seq_len: int,
    epochs: int,
    seed: int = 42,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float], Optional[float], str, str]:
    """Train dual-head PyTorch LSTM with strict validation-only early stopping."""
    if not TORCH_AVAILABLE:
        return None, None, None, None, None, "unavailable", "PyTorch not installed — using XGBoost only."

    torch.manual_seed(seed)
    np.random.seed(seed)
    device_str = _select_device()
    device = torch.device(device_str)

    valid_fit = fit_idx[fit_idx >= (seq_len - 1)]
    if len(valid_fit) < 40:
        return (
            None,
            None,
            None,
            None,
            None,
            device_str,
            "Insufficient bars for LSTM sequence training — using XGBoost only.",
        )

    X_fit_seq = _build_windows(X_all_scaled, valid_fit, seq_len)
    X_val_seq = _build_windows(X_all_scaled, val_idx, seq_len)
    X_test_seq = _build_windows(X_all_scaled, test_idx, seq_len)
    X_live_seq = _build_windows(X_all_scaled, np.array([live_idx]), seq_len)

    # Fit target return scaler strictly on training-fit targets
    ret_scaler = StandardScaler()
    y_ret_fit_s = ret_scaler.fit_transform(y_ret_all[valid_fit].reshape(-1, 1)).ravel().astype(np.float32)
    y_ret_val_s = ret_scaler.transform(y_ret_all[val_idx].reshape(-1, 1)).ravel().astype(np.float32)
    y_dir_fit = y_dir_all[valid_fit].astype(np.float32)
    y_dir_val = y_dir_all[val_idx].astype(np.float32)

    batch_size = min(64, max(16, len(valid_fit) // 16))
    train_ds = TensorDataset(
        torch.from_numpy(X_fit_seq),
        torch.from_numpy(y_dir_fit),
        torch.from_numpy(y_ret_fit_s),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)

    model = FinancialLSTM(n_features=X_all_scaled.shape[1], hidden_size=48, num_layers=2, dropout=0.25).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    bce_loss_fn = nn.BCEWithLogitsLoss()
    reg_loss_fn = nn.HuberLoss(delta=1.0)

    xv_t = torch.from_numpy(X_val_seq).to(device)
    ydv_t = torch.from_numpy(y_dir_val).to(device)
    yrv_t = torch.from_numpy(y_ret_val_s).to(device)

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience = 6
    epochs_no_improve = 0

    for _ in range(epochs):
        model.train()
        for xb, ydb, yrb in train_loader:
            xb, ydb, yrb = xb.to(device), ydb.to(device), yrb.to(device)
            optimizer.zero_grad()
            logits, ret_pred = model(xb)
            loss = 0.5 * bce_loss_fn(logits, ydb) + 0.5 * reg_loss_fn(ret_pred, yrb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            v_logits, v_ret = model(xv_t)
            val_loss = float(
                (0.5 * bce_loss_fn(v_logits, ydv_t) + 0.5 * reg_loss_fn(v_ret, yrv_t)).item()
            )
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_weights)
    model.eval()

    with torch.no_grad():
        val_l, _ = model(xv_t)
        test_l, test_r = model(torch.from_numpy(X_test_seq).to(device))
        live_l, live_r = model(torch.from_numpy(X_live_seq).to(device))

        val_prob = torch.sigmoid(val_l).cpu().numpy().astype(float)
        test_prob = torch.sigmoid(test_l).cpu().numpy().astype(float)
        live_prob = float(torch.sigmoid(live_l).cpu().item())

        test_ret_s = test_r.cpu().numpy().reshape(-1, 1)
        live_ret_s = live_r.cpu().numpy().reshape(-1, 1)

    test_ret = ret_scaler.inverse_transform(test_ret_s).ravel().astype(float)
    live_ret = float(ret_scaler.inverse_transform(live_ret_s).ravel()[0])

    # Clip runaway return outputs defensively to ±15% per bar horizon
    test_ret = np.clip(test_ret, -0.15, 0.15)
    live_ret = float(np.clip(live_ret, -0.15, 0.15))

    return val_prob, test_prob, test_ret, live_prob, live_ret, device_str, "Active"


def _compute_xai(
    xgb_clf: xgb.XGBClassifier,
    X_test_scaled: np.ndarray,
    X_live_scaled: np.ndarray,
    feature_cols: List[str],
    live_raw_values: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Compute local current-bar and global feature contributions using SHAP / native TreeSHAP."""
    n_features = len(feature_cols)
    sample_n = min(len(X_test_scaled), 200)
    X_global = X_test_scaled[-sample_n:]

    local_vals: Optional[np.ndarray] = None
    global_abs: Optional[np.ndarray] = None
    method = "XGBoost Gain Importance"

    # Method 1: shap.TreeExplainer (supported cleanly on shap>=0.51.0 with XGBoost 3.x)
    if SHAP_AVAILABLE:
        try:
            explainer = shap.TreeExplainer(xgb_clf)
            raw_live = explainer.shap_values(X_live_scaled)
            raw_glob = explainer.shap_values(X_global)

            def _extract_pos_class(arr) -> np.ndarray:
                if isinstance(arr, list):
                    return np.asarray(arr[-1], dtype=float)
                a = np.asarray(arr, dtype=float)
                if a.ndim == 3:
                    return a[:, :, -1]
                return a

            lv = _extract_pos_class(raw_live)
            gv = _extract_pos_class(raw_glob)
            if lv.shape[-1] == n_features and gv.shape[-1] == n_features:
                local_vals = lv[0]
                global_abs = np.mean(np.abs(gv), axis=0)
                method = "SHAP TreeExplainer"
        except Exception:
            local_vals = None
            global_abs = None

    # Method 2: XGBoost C++ native exact TreeSHAP (pred_contribs=True, zero version bugs)
    if local_vals is None:
        try:
            booster = xgb_clf.get_booster()
            d_live = xgb.DMatrix(X_live_scaled, feature_names=feature_cols)
            d_glob = xgb.DMatrix(X_global, feature_names=feature_cols)
            c_live = booster.predict(d_live, pred_contribs=True)
            c_glob = booster.predict(d_glob, pred_contribs=True)
            local_vals = np.asarray(c_live[0, :-1], dtype=float)
            global_abs = np.mean(np.abs(np.asarray(c_glob[:, :-1], dtype=float)), axis=0)
            method = "XGBoost Native TreeSHAP"
        except Exception:
            local_vals = None
            global_abs = None

    # Method 3: Gain importance fallback (unsigned)
    if local_vals is None or global_abs is None:
        imp = np.asarray(xgb_clf.feature_importances_, dtype=float)
        local_vals = imp
        global_abs = imp
        method = "XGBoost Gain Importance"

    local_df = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Contribution": local_vals,
            "Abs_Contribution": np.abs(local_vals),
            "Current_Value": live_raw_values,
            "Impact": ["Bullish (+)" if v >= 0 else "Bearish (-)" for v in local_vals],
        }
    ).sort_values("Abs_Contribution", ascending=False).reset_index(drop=True)

    global_df = pd.DataFrame(
        {
            "Feature": feature_cols,
            "Mean_Abs_Importance": global_abs,
        }
    ).sort_values("Mean_Abs_Importance", ascending=False).reset_index(drop=True)

    return local_df, global_df, method


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    try:
        return float(roc_auc_score(y_true, y_prob))
    except Exception:
        return float("nan")


def reblend_results(bundle: EnsembleBundle, xgb_weight: float) -> EnsembleBundle:
    """Re-blend XGBoost and LSTM outputs instantaneously without retraining."""
    w_xgb = float(np.clip(xgb_weight, 0.0, 1.0)) if bundle.lstm_available else 1.0
    w_lstm = 1.0 - w_xgb

    if bundle.lstm_available and bundle.lstm_val_prob is not None and bundle.lstm_test_prob is not None and bundle.lstm_test_ret is not None and bundle.lstm_live_prob is not None and bundle.lstm_live_ret is not None:
        p_val_raw = w_xgb * bundle.xgb_val_prob + w_lstm * bundle.lstm_val_prob
        p_test_raw = w_xgb * bundle.xgb_test_prob + w_lstm * bundle.lstm_test_prob
        p_live_raw = w_xgb * bundle.xgb_live_prob + w_lstm * bundle.lstm_live_prob

        r_test_mid = w_xgb * bundle.xgb_test_q50 + w_lstm * bundle.lstm_test_ret
        r_live_mid = w_xgb * bundle.xgb_live_q50 + w_lstm * bundle.lstm_live_ret

        disagree_test = min(w_xgb, w_lstm) * 0.5 * np.abs(bundle.xgb_test_q50 - bundle.lstm_test_ret)
        disagree_live = min(w_xgb, w_lstm) * 0.5 * abs(bundle.xgb_live_q50 - bundle.lstm_live_ret)
    else:
        p_val_raw = bundle.xgb_val_prob.copy()
        p_test_raw = bundle.xgb_test_prob.copy()
        p_live_raw = float(bundle.xgb_live_prob)

        r_test_mid = bundle.xgb_test_q50.copy()
        r_live_mid = float(bundle.xgb_live_q50)

        disagree_test = np.zeros_like(bundle.xgb_test_q50)
        disagree_live = 0.0

    # Calibrate blended probabilities strictly on validation slice
    p_test_cal, p_live_cal, cal_applied = _calibrate_probabilities(
        p_val_raw, bundle.val_y_dir, p_test_raw, p_live_raw
    )

    # Guarantee non-crossing prediction interval anchored around blended median
    down_spread_test = np.maximum(bundle.xgb_test_q50 - bundle.xgb_test_q10, 0.0)
    up_spread_test = np.maximum(bundle.xgb_test_q90 - bundle.xgb_test_q50, 0.0)
    r_test_low = r_test_mid - down_spread_test - disagree_test
    r_test_high = r_test_mid + up_spread_test + disagree_test

    down_spread_live = max(bundle.xgb_live_q50 - bundle.xgb_live_q10, 0.0)
    up_spread_live = max(bundle.xgb_live_q90 - bundle.xgb_live_q50, 0.0)
    r_live_low = r_live_mid - down_spread_live - disagree_live
    r_live_high = r_live_mid + up_spread_live + disagree_live

    # Convert log-returns to positive price bounds
    p_now = bundle.current_price
    price_low = p_now * float(np.exp(r_live_low))
    price_mid = p_now * float(np.exp(r_live_mid))
    price_high = p_now * float(np.exp(r_live_high))

    signal_label = "BULLISH" if p_live_cal >= 0.5 else "BEARISH"
    confidence = p_live_cal if p_live_cal >= 0.5 else (1.0 - p_live_cal)
    if confidence >= 0.65:
        conviction_note = "High Conviction"
    elif confidence >= 0.55:
        conviction_note = "Moderate Conviction"
    else:
        conviction_note = "Low Conviction (Neutral Zone)"

    live_forecast = LiveForecast(
        current_ts=bundle.current_ts,
        current_price=p_now,
        prob_bullish=float(p_live_cal),
        prob_bullish_raw=float(p_live_raw),
        signal_label=signal_label,
        conviction_note=conviction_note,
        confidence_pct=float(confidence * 100.0),
        expected_return=float(r_live_mid),
        lower_return=float(r_live_low),
        upper_return=float(r_live_high),
        price_lower=price_low,
        price_mid=price_mid,
        price_upper=price_high,
        xgb_prob_bullish=float(bundle.xgb_live_prob),
        xgb_q10_price=p_now * float(np.exp(bundle.xgb_live_q10)),
        xgb_q50_price=p_now * float(np.exp(bundle.xgb_live_q50)),
        xgb_q90_price=p_now * float(np.exp(bundle.xgb_live_q90)),
        lstm_prob_bullish=float(bundle.lstm_live_prob) if bundle.lstm_live_prob is not None else None,
        lstm_price_mid=(
            p_now * float(np.exp(bundle.lstm_live_ret))
            if bundle.lstm_live_ret is not None
            else None
        ),
        calibration_applied=cal_applied,
    )

    # Test-set prices & evaluation frame
    pred_close_low = bundle.test_base_close * np.exp(r_test_low)
    pred_close_mid = bundle.test_base_close * np.exp(r_test_mid)
    pred_close_high = bundle.test_base_close * np.exp(r_test_high)
    y_pred_dir = (p_test_cal >= 0.5).astype(int)

    in_band = (bundle.test_actual_close >= pred_close_low) & (
        bundle.test_actual_close <= pred_close_high
    )
    coverage_80 = float(np.mean(in_band))

    ens_dir_acc = float(accuracy_score(bundle.test_y_dir, y_pred_dir))
    ens_auc = _safe_auc(bundle.test_y_dir, p_test_cal)
    ens_brier = float(brier_score_loss(bundle.test_y_dir, p_test_cal))
    ens_p_mae = float(mean_absolute_error(bundle.test_actual_close, pred_close_mid))
    ens_p_rmse = float(np.sqrt(mean_squared_error(bundle.test_actual_close, pred_close_mid)))
    ens_r_mae = float(mean_absolute_error(bundle.test_y_ret, r_test_mid))
    ens_r_rmse = float(np.sqrt(mean_squared_error(bundle.test_y_ret, r_test_mid)))
    cm = confusion_matrix(bundle.test_y_dir, y_pred_dir, labels=[0, 1])

    # Individual model rows & naive baselines for honest comparison
    xgb_pred_dir = (bundle.xgb_test_prob >= 0.5).astype(int)
    xgb_pred_close = bundle.test_base_close * np.exp(bundle.xgb_test_q50)
    pin10 = float(mean_pinball_loss(bundle.test_y_ret, bundle.xgb_test_q10, alpha=0.10))
    pin50 = float(mean_pinball_loss(bundle.test_y_ret, bundle.xgb_test_q50, alpha=0.50))
    pin90 = float(mean_pinball_loss(bundle.test_y_ret, bundle.xgb_test_q90, alpha=0.90))

    rows = [
        {
            "Model": "Ensemble (Calibrated)" if cal_applied else "Ensemble (Raw Blend)",
            "Dir Accuracy": ens_dir_acc,
            "ROC-AUC": ens_auc,
            "Precision": float(precision_score(bundle.test_y_dir, y_pred_dir, zero_division=0)),
            "Recall": float(recall_score(bundle.test_y_dir, y_pred_dir, zero_division=0)),
            "F1": float(f1_score(bundle.test_y_dir, y_pred_dir, zero_division=0)),
            "Brier Score": ens_brier,
            "Price MAE": ens_p_mae,
            "Price RMSE": ens_p_rmse,
            "Ret RMSE (%)": ens_r_rmse * 100.0,
        },
        {
            "Model": "XGBoost (Clf + Q50)",
            "Dir Accuracy": float(accuracy_score(bundle.test_y_dir, xgb_pred_dir)),
            "ROC-AUC": _safe_auc(bundle.test_y_dir, bundle.xgb_test_prob),
            "Precision": float(precision_score(bundle.test_y_dir, xgb_pred_dir, zero_division=0)),
            "Recall": float(recall_score(bundle.test_y_dir, xgb_pred_dir, zero_division=0)),
            "F1": float(f1_score(bundle.test_y_dir, xgb_pred_dir, zero_division=0)),
            "Brier Score": float(brier_score_loss(bundle.test_y_dir, np.clip(bundle.xgb_test_prob, 1e-4, 1 - 1e-4))),
            "Price MAE": float(mean_absolute_error(bundle.test_actual_close, xgb_pred_close)),
            "Price RMSE": float(np.sqrt(mean_squared_error(bundle.test_actual_close, xgb_pred_close))),
            "Ret RMSE (%)": float(np.sqrt(mean_squared_error(bundle.test_y_ret, bundle.xgb_test_q50))) * 100.0,
        },
    ]

    if bundle.lstm_available and bundle.lstm_test_prob is not None and bundle.lstm_test_ret is not None:
        lstm_pred_dir = (bundle.lstm_test_prob >= 0.5).astype(int)
        lstm_pred_close = bundle.test_base_close * np.exp(bundle.lstm_test_ret)
        rows.append(
            {
                "Model": "PyTorch LSTM",
                "Dir Accuracy": float(accuracy_score(bundle.test_y_dir, lstm_pred_dir)),
                "ROC-AUC": _safe_auc(bundle.test_y_dir, bundle.lstm_test_prob),
                "Precision": float(precision_score(bundle.test_y_dir, lstm_pred_dir, zero_division=0)),
                "Recall": float(recall_score(bundle.test_y_dir, lstm_pred_dir, zero_division=0)),
                "F1": float(f1_score(bundle.test_y_dir, lstm_pred_dir, zero_division=0)),
                "Brier Score": float(brier_score_loss(bundle.test_y_dir, np.clip(bundle.lstm_test_prob, 1e-4, 1 - 1e-4))),
                "Price MAE": float(mean_absolute_error(bundle.test_actual_close, lstm_pred_close)),
                "Price RMSE": float(np.sqrt(mean_squared_error(bundle.test_actual_close, lstm_pred_close))),
                "Ret RMSE (%)": float(np.sqrt(mean_squared_error(bundle.test_y_ret, bundle.lstm_test_ret))) * 100.0,
            }
        )

    # Naive persistence baseline (predict 0 return & always majority training class)
    maj_class = int(np.mean(bundle.val_y_dir) >= 0.5)
    naive_dir = np.full_like(bundle.test_y_dir, maj_class)
    rows.append(
        {
            "Model": "Naive Random Walk",
            "Dir Accuracy": float(accuracy_score(bundle.test_y_dir, naive_dir)),
            "ROC-AUC": 0.5,
            "Precision": float(precision_score(bundle.test_y_dir, naive_dir, zero_division=0)),
            "Recall": float(recall_score(bundle.test_y_dir, naive_dir, zero_division=0)),
            "F1": float(f1_score(bundle.test_y_dir, naive_dir, zero_division=0)),
            "Brier Score": 0.25,
            "Price MAE": float(mean_absolute_error(bundle.test_actual_close, bundle.test_base_close)),
            "Price RMSE": float(np.sqrt(mean_squared_error(bundle.test_actual_close, bundle.test_base_close))),
            "Ret RMSE (%)": float(np.sqrt(mean_squared_error(bundle.test_y_ret, np.zeros_like(bundle.test_y_ret)))) * 100.0,
        }
    )

    metrics_df = pd.DataFrame(rows)
    metrics_df.attrs["pinball_losses"] = {"q10": pin10, "q50": pin50, "q90": pin90}

    test_eval_df = pd.DataFrame(
        {
            "Actual_Close": bundle.test_actual_close,
            "Pred_Mid": pred_close_mid,
            "Pred_Low": pred_close_low,
            "Pred_High": pred_close_high,
            "Prob_Bullish": p_test_cal,
            "Actual_Dir": bundle.test_y_dir,
            "Pred_Dir": y_pred_dir,
            "In_Band": in_band,
        },
        index=bundle.test_timestamps,
    )

    return replace(
        bundle,
        xgb_weight=w_xgb,
        live_forecast=live_forecast,
        metrics_table=metrics_df,
        test_eval_df=test_eval_df,
        confusion_mat=cm,
        ensemble_dir_accuracy=ens_dir_acc,
        ensemble_roc_auc=ens_auc,
        ensemble_price_mae=ens_p_mae,
        ensemble_price_rmse=ens_p_rmse,
        ensemble_ret_mae=ens_r_mae,
        ensemble_ret_rmse=ens_r_rmse,
        interval_coverage_80=coverage_80,
    )


def train_ensemble(
    dataset: FeatureDataset,
    xgb_weight: float = 0.60,
    seq_len: int = 30,
    lstm_epochs: int = 20,
    test_ratio: float = 0.20,
    val_fraction: float = 0.15,
    random_state: int = 42,
) -> EnsembleBundle:
    """Train hybrid XGBoost + LSTM ensemble with strict chronological purged splits."""
    full_df = dataset.full_df
    model_df = dataset.model_df
    feature_cols = dataset.feature_cols
    h = dataset.horizon_bars

    n_total = len(model_df)
    if n_total < 120:
        raise ValueError(f"Need at least 120 labeled samples to train; got {n_total}.")

    # Chronological purged 3-way split: [fit] --(purge h)--> [val/calib] --(purge h)--> [test]
    test_size = max(int(n_total * test_ratio), 25)
    test_start = n_total - test_size
    val_end = max(test_start - h, 1)
    val_size = max(int(val_end * val_fraction), 25)
    val_start = val_end - val_size
    fit_end = val_start - h

    if fit_end < 60:
        # Shrink val/test slightly on compact intraday pulls
        test_size = max(int(n_total * 0.18), 20)
        test_start = n_total - test_size
        val_end = test_start - h
        val_size = max(int(val_end * 0.15), 20)
        val_start = val_end - val_size
        fit_end = val_start - h
        if fit_end < 45:
            raise ValueError(
                f"Dataset too small ({n_total} labeled bars) for purged chronological splitting. "
                "Please choose a longer lookback window."
            )

    # Adapt sequence length if needed so training sequences stay well-populated
    eff_seq_len = int(min(max(seq_len, 5), max(5, fit_end // 3)))

    fit_idx = np.arange(0, fit_end)
    val_idx = np.arange(val_start, val_end)
    test_idx = np.arange(test_start, n_total)
    live_idx = len(full_df) - 1

    X_all_raw = full_df[feature_cols].to_numpy(dtype=np.float64)
    y_ret_all = model_df["Target_Return"].to_numpy(dtype=np.float64)
    y_dir_all = model_df["Target_Dir"].to_numpy(dtype=np.int32)

    # Fit StandardScaler STRICTLY on the training-fit split to prevent leakage
    x_scaler = StandardScaler()
    x_scaler.fit(X_all_raw[fit_idx])
    X_all_scaled = np.clip(x_scaler.transform(X_all_raw), -8.0, 8.0).astype(np.float32)

    X_fit = X_all_scaled[fit_idx]
    X_val = X_all_scaled[val_idx]
    X_test = X_all_scaled[test_idx]
    X_live = X_all_scaled[live_idx : live_idx + 1]

    y_dir_fit = y_dir_all[fit_idx]
    y_dir_val = y_dir_all[val_idx]
    y_dir_test = y_dir_all[test_idx]

    y_ret_fit = y_ret_all[fit_idx]
    y_ret_val = y_ret_all[val_idx]
    y_ret_test = y_ret_all[test_idx]

    # ── 1. XGBoost Classifier ───────────────────────────────────────────────
    xgb_clf = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=400,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.80,
        colsample_bytree=0.80,
        min_child_weight=5,
        reg_alpha=0.10,
        reg_lambda=2.00,
        early_stopping_rounds=30,
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_clf.fit(X_fit, y_dir_fit, eval_set=[(X_val, y_dir_val)], verbose=False)
    xgb_val_prob = xgb_clf.predict_proba(X_val)[:, 1].astype(float)
    xgb_test_prob = xgb_clf.predict_proba(X_test)[:, 1].astype(float)
    xgb_live_prob = float(xgb_clf.predict_proba(X_live)[0, 1])

    # ── 2. XGBoost Quantile Regressors (0.10, 0.50, 0.90) ───────────────────
    q_test_preds: Dict[float, np.ndarray] = {}
    q_live_preds: Dict[float, float] = {}

    for alpha in (0.10, 0.50, 0.90):
        # Omit eval_metric so XGBoost uses pinball/quantile loss matching reg:quantileerror
        reg = xgb.XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=alpha,
            tree_method="hist",
            n_estimators=350,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_weight=5,
            reg_alpha=0.10,
            reg_lambda=2.00,
            early_stopping_rounds=25,
            random_state=random_state,
            n_jobs=-1,
        )
        reg.fit(X_fit, y_ret_fit, eval_set=[(X_val, y_ret_val)], verbose=False)
        q_test_preds[alpha] = reg.predict(X_test).astype(float)
        q_live_preds[alpha] = float(reg.predict(X_live)[0])

    # Enforce non-crossing quantiles row-wise (known limitation of tree quantile fits)
    test_q_mat = np.sort(
        np.column_stack([q_test_preds[0.10], q_test_preds[0.50], q_test_preds[0.90]]),
        axis=1,
    )
    live_q_vec = np.sort(np.array([q_live_preds[0.10], q_live_preds[0.50], q_live_preds[0.90]]))

    # ── 3. PyTorch LSTM ─────────────────────────────────────────────────────
    (
        lstm_val_prob,
        lstm_test_prob,
        lstm_test_ret,
        lstm_live_prob,
        lstm_live_ret,
        device_used,
        lstm_note,
    ) = _train_lstm(
        X_all_scaled=X_all_scaled,
        y_ret_all=y_ret_all,
        y_dir_all=y_dir_all,
        fit_idx=fit_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        live_idx=live_idx,
        seq_len=eff_seq_len,
        epochs=lstm_epochs,
        seed=random_state,
    )
    lstm_ok = (
        lstm_val_prob is not None
        and lstm_test_prob is not None
        and lstm_test_ret is not None
        and lstm_live_prob is not None
        and lstm_live_ret is not None
    )

    # ── 4. Explainable AI (Current Bar + Global) ────────────────────────────
    local_xai_df, global_xai_df, xai_method = _compute_xai(
        xgb_clf=xgb_clf,
        X_test_scaled=X_test,
        X_live_scaled=X_live,
        feature_cols=feature_cols,
        live_raw_values=X_all_raw[live_idx],
    )

    split_dates = {
        "fit": f"{model_df.index[fit_idx[0]].strftime('%Y-%m-%d')} → {model_df.index[fit_idx[-1]].strftime('%Y-%m-%d')}",
        "val": f"{model_df.index[val_idx[0]].strftime('%Y-%m-%d')} → {model_df.index[val_idx[-1]].strftime('%Y-%m-%d')}",
        "test": f"{model_df.index[test_idx[0]].strftime('%Y-%m-%d')} → {model_df.index[test_idx[-1]].strftime('%Y-%m-%d')}",
    }

    placeholder_live = LiveForecast(
        current_ts=full_df.index[live_idx],
        current_price=float(full_df["Close"].iloc[live_idx]),
        prob_bullish=0.5,
        prob_bullish_raw=0.5,
        signal_label="BULLISH",
        conviction_note="Pending",
        confidence_pct=50.0,
        expected_return=0.0,
        lower_return=0.0,
        upper_return=0.0,
        price_lower=float(full_df["Close"].iloc[live_idx]),
        price_mid=float(full_df["Close"].iloc[live_idx]),
        price_upper=float(full_df["Close"].iloc[live_idx]),
        xgb_prob_bullish=xgb_live_prob,
        xgb_q10_price=float(full_df["Close"].iloc[live_idx]),
        xgb_q50_price=float(full_df["Close"].iloc[live_idx]),
        xgb_q90_price=float(full_df["Close"].iloc[live_idx]),
        lstm_prob_bullish=lstm_live_prob,
        lstm_price_mid=None,
        calibration_applied=False,
    )

    raw_bundle = EnsembleBundle(
        feature_cols=feature_cols,
        horizon_bars=h,
        seq_len=eff_seq_len,
        xgb_weight=xgb_weight,
        lstm_available=lstm_ok,
        lstm_status_note=lstm_note,
        device_used=device_used,
        xai_method=xai_method,
        n_fit=len(fit_idx),
        n_val=len(val_idx),
        n_test=len(test_idx),
        split_dates=split_dates,
        val_y_dir=y_dir_val,
        test_timestamps=model_df.index[test_idx],
        test_base_close=model_df["Close"].to_numpy(dtype=np.float64)[test_idx],
        test_actual_close=model_df["Target_Close"].to_numpy(dtype=np.float64)[test_idx],
        test_y_ret=y_ret_test,
        test_y_dir=y_dir_test,
        xgb_val_prob=xgb_val_prob,
        xgb_test_prob=xgb_test_prob,
        xgb_test_q10=test_q_mat[:, 0],
        xgb_test_q50=test_q_mat[:, 1],
        xgb_test_q90=test_q_mat[:, 2],
        lstm_val_prob=lstm_val_prob,
        lstm_test_prob=lstm_test_prob,
        lstm_test_ret=lstm_test_ret,
        current_ts=full_df.index[live_idx],
        current_price=float(full_df["Close"].iloc[live_idx]),
        xgb_live_prob=xgb_live_prob,
        xgb_live_q10=float(live_q_vec[0]),
        xgb_live_q50=float(live_q_vec[1]),
        xgb_live_q90=float(live_q_vec[2]),
        lstm_live_prob=lstm_live_prob,
        lstm_live_ret=lstm_live_ret,
        local_xai_df=local_xai_df,
        global_xai_df=global_xai_df,
        live_forecast=placeholder_live,
        metrics_table=pd.DataFrame(),
        test_eval_df=pd.DataFrame(),
        confusion_mat=np.zeros((2, 2), dtype=int),
        ensemble_dir_accuracy=0.0,
        ensemble_roc_auc=0.5,
        ensemble_price_mae=0.0,
        ensemble_price_rmse=0.0,
        ensemble_ret_mae=0.0,
        ensemble_ret_rmse=0.0,
        interval_coverage_80=0.0,
    )

    return reblend_results(raw_bundle, xgb_weight=xgb_weight)
