"""Stationarity testing, ARIMA/SARIMA order selection, Kalman-filter fitting, and OOS residuals."""

import json
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss


def run_stationarity_tests(y_train_series: pd.Series) -> Dict[str, object]:
    """Run ADF and KPSS tests on raw (d=0) and first-differenced (d=1) training AQI series."""
    y_observed = y_train_series.dropna()
    adf_raw = adfuller(y_observed)
    kpss_raw = kpss(y_observed, regression="c", nlags="auto")

    y_diff = y_observed.diff().dropna()
    adf_diff = adfuller(y_diff)
    kpss_diff = kpss(y_diff, regression="c", nlags="auto")

    return {
        "n_observed": len(y_observed),
        "raw": {
            "adf_stat": float(adf_raw[0]),
            "adf_pvalue": float(adf_raw[1]),
            "kpss_stat": float(kpss_raw[0]),
            "kpss_pvalue": float(kpss_raw[1]),
        },
        "diff_1": {
            "adf_stat": float(adf_diff[0]),
            "adf_pvalue": float(adf_diff[1]),
            "kpss_stat": float(kpss_diff[0]),
            "kpss_pvalue": float(kpss_diff[1]),
        },
    }


def evaluate_arima_candidates(
    y_train_series: pd.Series,
    y_val_series: pd.Series,
    candidate_orders: Optional[List[Tuple[int, int, int]]] = None,
    sarima_candidates: Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int, int]]]] = None,
    output_csv: Optional[str] = None,
) -> pd.DataFrame:
    """Compare non-seasonal ARIMA and weekly SARIMA candidates on training AIC/BIC and val RMSE."""
    if candidate_orders is None:
        candidate_orders = [
            (1, 1, 0),
            (0, 1, 1),
            (1, 1, 1),
            (2, 1, 0),
            (2, 1, 1),
            (3, 1, 1),
            (2, 1, 2),
        ]
    if sarima_candidates is None:
        sarima_candidates = [
            ((2, 1, 1), (1, 0, 0, 7)),
            ((2, 1, 1), (0, 0, 1, 7)),
            ((2, 1, 1), (1, 0, 1, 7)),
        ]

    arima_results = []
    for order in candidate_orders:
        m = ARIMA(y_train_series, order=order).fit()
        ext = m.append(y_val_series, refit=False)
        p_val = ext.fittedvalues.loc[y_val_series.index]
        rmse_val = float(np.sqrt(np.mean((y_val_series - p_val) ** 2)))
        mae_val = float(np.mean(np.abs(y_val_series - p_val)))
        arima_results.append({
            "Model": f"ARIMA{order}",
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "Seasonal": "None",
            "AIC": round(m.aic, 2),
            "BIC": round(m.bic, 2),
            "Val_RMSE": round(rmse_val, 3),
            "Val_MAE": round(mae_val, 3),
        })

    for order, s_order in sarima_candidates:
        sm = SARIMAX(
            y_train_series,
            order=order,
            seasonal_order=s_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        ext = sm.append(y_val_series, refit=False)
        p_val = ext.fittedvalues.loc[y_val_series.index]
        rmse_val = float(np.sqrt(np.mean((y_val_series - p_val) ** 2)))
        mae_val = float(np.mean(np.abs(y_val_series - p_val)))
        arima_results.append({
            "Model": f"SARIMA{order}x{s_order}",
            "p": order[0],
            "d": order[1],
            "q": order[2],
            "Seasonal": str(s_order),
            "AIC": round(sm.aic, 2),
            "BIC": round(sm.bic, 2),
            "Val_RMSE": round(rmse_val, 3),
            "Val_MAE": round(mae_val, 3),
        })

    order_comparison_df = pd.DataFrame(arima_results)
    if output_csv is not None:
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        order_comparison_df.to_csv(output_csv, index=False)
    return order_comparison_df


def fit_arima_model(
    y_train_series: pd.Series,
    order: Tuple[int, int, int] = (2, 1, 1),
    model_path: Optional[str] = None,
    params_path: Optional[str] = None,
):
    """Fit ARIMA on a continuous daily series (Kalman filter handles missing Target_AQI natively)."""
    fitted = ARIMA(y_train_series, order=order).fit()

    if model_path is not None:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(fitted, f)

    if params_path is not None:
        os.makedirs(os.path.dirname(params_path), exist_ok=True)
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "order": list(order),
                    "aic": round(float(fitted.aic), 2),
                    "bic": round(float(fitted.bic), 2),
                    "ar_params": [float(x) for x in fitted.arparams],
                    "ma_params": [float(x) for x in fitted.maparams],
                },
                f,
                indent=2,
            )
    return fitted


def forecast_arima_oos(
    fit_arima,
    y_val_series: pd.Series,
    y_test_series: pd.Series,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Generate 1-step-ahead out-of-sample forecasts and residuals without refitting."""
    val_extension = fit_arima.append(y_val_series, refit=False)
    val_forecasts = val_extension.fittedvalues.loc[y_val_series.index]
    val_residuals = y_val_series - val_forecasts

    test_extension = val_extension.append(y_test_series, refit=False)
    test_forecasts = test_extension.fittedvalues.loc[y_test_series.index]
    test_residuals = y_test_series - test_forecasts

    return val_forecasts, val_residuals, test_forecasts, test_residuals


def generate_walkforward_residuals(
    y_train_series: pd.Series,
    y_val_series: pd.Series,
    val_forecasts: pd.Series,
    y_test_series: pd.Series,
    test_forecasts: pd.Series,
    order: Tuple[int, int, int] = (2, 1, 1),
    init_window: int = 365,
    step_refit: int = 90,
    output_dir: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate leakage-safe walk-forward OOS training residuals and package val/test residuals."""
    train_oos_preds_list = []
    for i in range(init_window, len(y_train_series), step_refit):
        fit_k = ARIMA(y_train_series.iloc[:i], order=order).fit()
        sub_end = min(i + step_refit, len(y_train_series))
        ext = fit_k.append(y_train_series.iloc[i:sub_end], refit=False)
        p = ext.fittedvalues.loc[y_train_series.iloc[i:sub_end].index]
        train_oos_preds_list.append(p)

    train_oos_preds = pd.concat(train_oos_preds_list)
    train_oos_resid = y_train_series.loc[train_oos_preds.index] - train_oos_preds

    train_res_df = pd.DataFrame({
        "Date": train_oos_preds.index,
        "Target_AQI": y_train_series.loc[train_oos_preds.index].values,
        "ARIMA_Pred": train_oos_preds.values,
        "ARIMA_Resid": train_oos_resid.values,
        "Split": "Train_OOS",
    })
    val_res_df = pd.DataFrame({
        "Date": y_val_series.index,
        "Target_AQI": y_val_series.values,
        "ARIMA_Pred": val_forecasts.values,
        "ARIMA_Resid": (y_val_series - val_forecasts).values,
        "Split": "Val",
    })
    test_res_df = pd.DataFrame({
        "Date": y_test_series.index,
        "Target_AQI": y_test_series.values,
        "ARIMA_Pred": test_forecasts.values,
        "ARIMA_Resid": (y_test_series - test_forecasts).values,
        "Split": "Test",
    })
    all_forecasts_df = pd.concat([train_res_df, val_res_df, test_res_df], ignore_index=True)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        train_res_df.to_csv(os.path.join(output_dir, "arima_residuals_train.csv"), index=False)
        val_res_df.to_csv(os.path.join(output_dir, "arima_residuals_val.csv"), index=False)
        test_res_df.to_csv(os.path.join(output_dir, "arima_residuals_test.csv"), index=False)
        all_forecasts_df.to_csv(os.path.join(output_dir, "arima_forecasts_all.csv"), index=False)

    return train_res_df, val_res_df, test_res_df, all_forecasts_df
