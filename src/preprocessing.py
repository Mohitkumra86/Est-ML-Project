"""Data loading, city filtering, auditing, and causal split-isolated imputation."""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_FEATURES: List[str] = [
    "Date", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"
]
POLLUTANT_COLS: List[str] = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "AQI"]


def load_raw_data(raw_path: str) -> pd.DataFrame:
    """Load the raw CPCB city_day CSV dataset with parsed Date column."""
    return pd.read_csv(raw_path, parse_dates=["Date"])


def filter_city_data(
    raw_df: pd.DataFrame,
    city: str = "Delhi",
    features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Filter raw dataset for a target city, sort chronologically, and select columns."""
    cols = features if features is not None else DEFAULT_FEATURES
    city_df = (
        raw_df[raw_df["City"] == city]
        .copy()
        .sort_values("Date")
        .reset_index(drop=True)[cols]
    )
    return city_df


def check_temporal_continuity(df: pd.DataFrame) -> Dict[str, object]:
    """Verify monotonic timestamps, zero duplicates, and unbroken daily calendar continuity."""
    is_monotonic = bool(df["Date"].is_monotonic_increasing)
    duplicate_count = int(df["Date"].duplicated().sum())
    expected_days = int((df["Date"].max() - df["Date"].min()).days + 1)
    actual_days = len(df)
    return {
        "is_monotonic": is_monotonic,
        "duplicate_count": duplicate_count,
        "expected_days": expected_days,
        "actual_days": actual_days,
        "missing_calendar_dates": expected_days - actual_days,
    }


def audit_outliers_iqr(
    df: pd.DataFrame,
    pollutant_cols: Optional[List[str]] = None,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """Audit extreme pollution spikes using 3x IQR outer fences (without trimming)."""
    cols = pollutant_cols if pollutant_cols is not None else POLLUTANT_COLS
    records = []
    for col in cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + multiplier * iqr
        spikes = int((series > upper_fence).sum())
        records.append({
            "Pollutant": col,
            "Q1": q1,
            "Q3": q3,
            "Upper_Fence": upper_fence,
            "Max": series.max(),
            "Spikes": spikes,
        })
    return pd.DataFrame(records)


def split_and_clean_co(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replace CO=0 telemetry artefacts with NaN and split chronologically (80/10/10)."""
    n_total = len(df)
    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))

    preclean = df.copy()
    preclean["CO"] = preclean["CO"].replace(0, np.nan)

    train_raw_split = preclean.iloc[:train_end].copy()
    val_raw_split = preclean.iloc[train_end:val_end].copy()
    test_raw_split = preclean.iloc[val_end:].copy()
    return train_raw_split, val_raw_split, test_raw_split


def causal_imputation(
    train_raw_split: pd.DataFrame,
    val_raw_split: pd.DataFrame,
    test_raw_split: pd.DataFrame,
    pollutant_cols: Optional[List[str]] = None,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """Apply split-isolated causal forward-fill to feature inputs while preserving raw Target_AQI NaNs.

    Preserves the continuous daily calendar index (`asfreq('D')`). Missing raw AQI labels
    in `Target_AQI` remain `NaN` so they are never fabricated or used in supervised loss.
    """
    cols = pollutant_cols if pollutant_cols is not None else POLLUTANT_COLS

    train_clean = train_raw_split.set_index("Date").asfreq("D")
    train_clean["Target_AQI"] = train_clean["AQI"].copy()

    # Strictly past-only causal ffill for historical feature input construction
    for col in cols:
        train_clean[col] = train_clean[col].ffill().clip(lower=0)
    train_clean = train_clean.reset_index()

    val_clean = val_raw_split.copy().reset_index(drop=True)
    val_clean["Target_AQI"] = val_clean["AQI"].copy()

    test_clean = test_raw_split.copy().reset_index(drop=True)
    test_clean["Target_AQI"] = test_clean["AQI"].copy()

    delhi_clean = pd.concat([train_clean, val_clean, test_clean], ignore_index=True)

    if output_path is not None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        delhi_clean.to_csv(output_path, index=False)

    return delhi_clean
