"""Causal lag, rolling, cyclical calendar feature engineering and composite selection."""

import os
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression

FINAL_15_FEATURES: List[str] = [
    "AQI_lag1",
    "AQI_lag2",
    "AQI_lag3",
    "AQI_lag7",
    "PM2.5_lag1",
    "PM10_lag1",
    "NO2_lag1",
    "SO2_lag1",
    "CO_lag1",
    "O3_lag1",
    "AQI_roll_mean7",
    "AQI_roll_std7",
    "AQI_roll_mean14",
    "Month_cos",
    "DayOfYear_cos",
]


def create_lag_and_rolling_features(
    delhi_clean: pd.DataFrame,
    warmup_days: int = 14,
) -> pd.DataFrame:
    """Construct strictly causal lag (t-1..t-7), shifted rolling, and cyclical calendar features.

    Drops only the initial `warmup_days` rows so the continuous daily calendar and any
    unobserved `Target_AQI` NaNs remain intact.
    """
    df_eng = delhi_clean.copy()
    df_eng["Date"] = pd.to_datetime(df_eng["Date"])

    # Autoregressive AQI lags
    for lag in (1, 2, 3, 7):
        df_eng[f"AQI_lag{lag}"] = df_eng["AQI"].shift(lag)

    # Pollutant lags
    for p in ("PM2.5", "PM10", "NO2", "SO2", "CO", "O3"):
        df_eng[f"{p}_lag1"] = df_eng[p].shift(1)
        df_eng[f"{p}_lag2"] = df_eng[p].shift(2)

    # Strictly shifted historical rolling statistics
    df_eng["AQI_roll_mean7"] = df_eng["AQI"].shift(1).rolling(window=7).mean()
    df_eng["AQI_roll_std7"] = df_eng["AQI"].shift(1).rolling(window=7).std()
    df_eng["AQI_roll_mean14"] = df_eng["AQI"].shift(1).rolling(window=14).mean()
    df_eng["AQI_roll_std14"] = df_eng["AQI"].shift(1).rolling(window=14).std()
    df_eng["PM2.5_roll_mean7"] = df_eng["PM2.5"].shift(1).rolling(window=7).mean()

    # Deterministic cyclical calendar encodings
    df_eng["Month"] = df_eng["Date"].dt.month
    df_eng["DayOfWeek"] = df_eng["Date"].dt.dayofweek
    df_eng["DayOfYear"] = df_eng["Date"].dt.dayofyear

    df_eng["DayOfWeek_sin"] = np.sin(2 * np.pi * df_eng["DayOfWeek"] / 7.0)
    df_eng["DayOfWeek_cos"] = np.cos(2 * np.pi * df_eng["DayOfWeek"] / 7.0)
    df_eng["Month_sin"] = np.sin(2 * np.pi * df_eng["Month"] / 12.0)
    df_eng["Month_cos"] = np.cos(2 * np.pi * df_eng["Month"] / 12.0)
    df_eng["DayOfYear_sin"] = np.sin(2 * np.pi * df_eng["DayOfYear"] / 365.25)
    df_eng["DayOfYear_cos"] = np.cos(2 * np.pi * df_eng["DayOfYear"] / 365.25)

    return df_eng.iloc[warmup_days:].copy().reset_index(drop=True)


def split_engineered_data(
    df_model_ready: pd.DataFrame,
    train_end_date: pd.Timestamp,
    val_end_date: pd.Timestamp,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split engineered dataset chronologically into train, validation, and test partitions."""
    train_df = df_model_ready[df_model_ready["Date"] <= train_end_date].copy()
    val_df = df_model_ready[
        (df_model_ready["Date"] > train_end_date)
        & (df_model_ready["Date"] <= val_end_date)
    ].copy()
    test_df = df_model_ready[df_model_ready["Date"] > val_end_date].copy()
    return train_df, val_df, test_df


def rank_and_select_features(
    train_df: pd.DataFrame,
    candidate_features: Optional[List[str]] = None,
    top_k: int = 15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, List[str]]:
    """Rank candidate features strictly on observed training Target_AQI via Pearson, MI, and RF."""
    if candidate_features is None:
        exclude = {
            "Date", "AQI", "Target_AQI", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3",
            "Month", "DayOfWeek", "DayOfYear",
        }
        candidate_features = [c for c in train_df.columns if c not in exclude]

    valid_mask = train_df["Target_AQI"].notna()
    X_valid = train_df.loc[valid_mask, candidate_features]
    y_valid = train_df.loc[valid_mask, "Target_AQI"]

    pearson_corr = X_valid.apply(lambda col: np.abs(np.corrcoef(col, y_valid)[0, 1]))
    mi_series = pd.Series(
        mutual_info_regression(X_valid, y_valid, random_state=random_state),
        index=candidate_features,
    )
    rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)
    rf.fit(X_valid, y_valid)
    rf_imp = pd.Series(rf.feature_importances_, index=candidate_features)

    rankings = pd.DataFrame({
        "Pearson_|r|": pearson_corr,
        "Mutual_Info": mi_series,
        "RF_Importance": rf_imp,
    })
    rankings["Pearson_Rank"] = rankings["Pearson_|r|"].rank(ascending=False)
    rankings["MI_Rank"] = rankings["Mutual_Info"].rank(ascending=False)
    rankings["RF_Rank"] = rankings["RF_Importance"].rank(ascending=False)
    rankings["Composite_Score"] = (
        0.35 * (rankings["Pearson_|r|"] / rankings["Pearson_|r|"].max())
        + 0.35 * (rankings["Mutual_Info"] / rankings["Mutual_Info"].max())
        + 0.30 * (rankings["RF_Importance"] / rankings["RF_Importance"].max())
    )
    rankings = rankings.sort_values("Composite_Score", ascending=False)
    selected = list(rankings.index[:top_k])
    return rankings, selected


def save_feature_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str,
    selected_features: Optional[List[str]] = None,
) -> None:
    """Persist train, validation, and test feature CSVs preserving Target_AQI."""
    os.makedirs(output_dir, exist_ok=True)
    cols = ["Date", "Target_AQI"] + (
        selected_features if selected_features is not None else FINAL_15_FEATURES
    )
    train_df[cols].to_csv(os.path.join(output_dir, "train_features.csv"), index=False)
    val_df[cols].to_csv(os.path.join(output_dir, "val_features.csv"), index=False)
    test_df[cols].to_csv(os.path.join(output_dir, "test_features.csv"), index=False)
