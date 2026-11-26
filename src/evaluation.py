"""Evaluation metrics (MAE, RMSE, R2, MAPE), day-by-day win rates, and 3-model comparison."""

import json
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 1e-5,
) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, and zero-safe MAPE on aligned arrays."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2 = float(r2_score(y_t, y_p))
    mape = float(np.mean(np.abs((y_t - y_p) / np.maximum(np.abs(y_t), eps))) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}


def compute_aqi_metrics(actual: np.ndarray, predicted: np.ndarray) -> Dict[str, float]:
    """Compute Phase 5 AQI metrics with 1.0 zero-safe denominator for MAPE."""
    return evaluate_forecast(actual, predicted, eps=1.0)


def compute_day_by_day_win_rates(comp_df: pd.DataFrame) -> Dict[str, Tuple[int, int, float]]:
    """Compute pairwise day-by-day absolute error win counts and percentages."""
    act = comp_df["Actual_AQI"].values
    arima_err = np.abs(act - comp_df["ARIMA_Pred"].values)
    lstm_err = np.abs(act - comp_df["Standalone_LSTM_Pred"].values)
    hybrid_err = np.abs(act - comp_df["Hybrid_Pred"].values)
    n_days = len(comp_df)

    lstm_vs_arima = int(np.sum(lstm_err < arima_err))
    lstm_vs_hybrid = int(np.sum(lstm_err < hybrid_err))
    hybrid_vs_arima = int(np.sum(hybrid_err < arima_err))

    return {
        "Standalone_vs_ARIMA": (lstm_vs_arima, n_days, lstm_vs_arima / n_days * 100.0),
        "Standalone_vs_Hybrid": (lstm_vs_hybrid, n_days, lstm_vs_hybrid / n_days * 100.0),
        "Hybrid_vs_ARIMA": (hybrid_vs_arima, n_days, hybrid_vs_arima / n_days * 100.0),
    }


def compare_three_models(
    hybrid_val: pd.DataFrame,
    hybrid_test: pd.DataFrame,
    val_sa_pred: np.ndarray,
    v_dt: Sequence,
    test_sa_pred: np.ndarray,
    te_dt: Sequence,
    output_dir: Optional[str] = None,
    model_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Evaluate ARIMA, Standalone LSTM, and Hybrid ARIMA-LSTM on strictly identical dates."""
    common_val_dates = list(hybrid_val["Date"].values)
    common_test_dates = list(hybrid_test["Date"].values)
    assert list(v_dt) == common_val_dates, "Val date mismatch!"
    assert list(te_dt) == common_test_dates, "Test date mismatch!"

    val_comp = pd.DataFrame({
        "Date": common_val_dates,
        "Actual_AQI": hybrid_val["Actual_AQI"].values,
        "ARIMA_Pred": hybrid_val["ARIMA_Pred"].values,
        "Standalone_LSTM_Pred": val_sa_pred,
        "Hybrid_Pred": hybrid_val["Hybrid_Pred"].values,
    })

    test_comp = pd.DataFrame({
        "Date": common_test_dates,
        "Actual_AQI": hybrid_test["Actual_AQI"].values,
        "ARIMA_Pred": hybrid_test["ARIMA_Pred"].values,
        "Standalone_LSTM_Pred": test_sa_pred,
        "Hybrid_Pred": hybrid_test["Hybrid_Pred"].values,
    })

    model_cols = ["ARIMA_Pred", "Standalone_LSTM_Pred", "Hybrid_Pred"]
    model_names = ["ARIMA(2,1,1)", "Standalone LSTM", "Hybrid ARIMA-LSTM"]

    val_metrics = {
        name: compute_aqi_metrics(val_comp["Actual_AQI"].values, val_comp[col].values)
        for col, name in zip(model_cols, model_names)
    }
    test_metrics = {
        name: compute_aqi_metrics(test_comp["Actual_AQI"].values, test_comp[col].values)
        for col, name in zip(model_cols, model_names)
    }

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        val_comp.to_csv(os.path.join(output_dir, "phase5_val_comparison.csv"), index=False)
        test_comp.to_csv(os.path.join(output_dir, "phase5_test_comparison.csv"), index=False)

    if model_dir is not None:
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "phase5_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "validation": val_metrics,
                    "test": test_metrics,
                    "common_val_dates": len(val_comp),
                    "common_test_dates": len(test_comp),
                },
                f,
                indent=2,
                default=float,
            )

    return val_comp, test_comp, val_metrics, test_metrics
