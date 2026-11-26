"""Hybrid ARIMA-LSTM residual integration and standalone multivariate LSTM baseline."""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .lstm_model import (
    LSTMResidualModel,
    create_sequences,
    fit_and_save_scalers,
    predict_lstm,
    scale_target_preserving_nans,
    train_lstm_model,
)


def generate_hybrid_predictions(
    df: pd.DataFrame,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    resid_model: LSTMResidualModel,
    features: List[str],
    seq_len: int,
) -> pd.DataFrame:
    """Compute additive Hybrid AQI = ARIMA_Pred + LSTM_Resid_Pred on aligned dates."""
    X_sc = x_scaler.transform(df[features].values)
    y_sc_vals = y_scaler.transform(df["ARIMA_Resid"].values.reshape(-1, 1)).ravel()
    X_seq, _, dates = create_sequences(X_sc, y_sc_vals, df["Date"].values, seq_len)

    pred_resid = predict_lstm(resid_model, X_seq, y_scaler)

    arima_map = dict(zip(df["Date"].values, df["ARIMA_Pred"].values))
    actual_map = dict(zip(df["Date"].values, df["Target_AQI"].values))
    arima_p = np.array([arima_map[d] for d in dates])
    actual_a = np.array([actual_map[d] for d in dates])

    return pd.DataFrame({
        "Date": dates,
        "Actual_AQI": actual_a,
        "ARIMA_Pred": arima_p,
        "LSTM_Resid_Pred": pred_resid,
        "Hybrid_Pred": arima_p + pred_resid,
    })


def train_and_predict_standalone_lstm(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    features: List[str],
    seq_len: int,
    model_path: Optional[str] = None,
    scalers_path: Optional[str] = None,
    history_path: Optional[str] = None,
    seed: int = 42,
) -> Tuple[LSTMResidualModel, StandardScaler, StandardScaler, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit scalers on observed training Target_AQI, train Standalone LSTM, and predict val/test."""
    x_sc_direct, y_sc_direct, _ = fit_and_save_scalers(
        df_train, features, target_col="Target_AQI", save_path=scalers_path
    )

    X_tr_d = x_sc_direct.transform(df_train[features].values)
    y_tr_d = scale_target_preserving_nans(df_train, y_sc_direct, target_col="Target_AQI")
    X_tr_sq, y_tr_sq, _ = create_sequences(X_tr_d, y_tr_d, df_train["Date"].values, seq_len)

    X_val_d = x_sc_direct.transform(df_val[features].values)
    y_val_d = y_sc_direct.transform(df_val["Target_AQI"].values.reshape(-1, 1)).ravel()
    X_v_sq, y_v_sq, v_dt = create_sequences(X_val_d, y_val_d, df_val["Date"].values, seq_len)

    X_test_d = x_sc_direct.transform(df_test[features].values)
    y_test_d = y_sc_direct.transform(df_test["Target_AQI"].values.reshape(-1, 1)).ravel()
    X_te_sq, _, te_dt = create_sequences(X_test_d, y_test_d, df_test["Date"].values, seq_len)

    standalone_model, _, _, _ = train_lstm_model(
        X_tr_sq,
        y_tr_sq,
        X_v_sq,
        y_v_sq,
        input_dim=len(features),
        hidden_dim=32,
        dropout=0.2,
        lr=0.005,
        weight_decay=1e-4,
        max_epochs=60,
        patience=12,
        lr_patience=4,
        use_huber=False,
        grad_clip=None,
        seed=seed,
        model_path=model_path,
        history_path=history_path,
    )

    val_sa_pred = predict_lstm(standalone_model, X_v_sq, y_sc_direct)
    test_sa_pred = predict_lstm(standalone_model, X_te_sq, y_sc_direct)

    return standalone_model, x_sc_direct, y_sc_direct, val_sa_pred, v_dt, test_sa_pred, te_dt
