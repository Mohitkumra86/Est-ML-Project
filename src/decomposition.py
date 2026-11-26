"""STL seasonal-trend decomposition utilities for annual and weekly AQI cycles."""

from typing import Tuple

import pandas as pd
from statsmodels.tsa.seasonal import DecomposeResult, STL


def run_stl_decomposition(
    train_df: pd.DataFrame,
    period: int = 365,
    seasonal: int = 13,
    robust: bool = True,
    target_col: str = "Target_AQI",
) -> Tuple[pd.Series, DecomposeResult]:
    """Run LOESS-based STL decomposition on the daily training AQI series."""
    df_copy = train_df.copy()
    df_copy["Date"] = pd.to_datetime(df_copy["Date"])
    train_ts = df_copy.set_index("Date")[target_col].asfreq("D")
    stl = STL(train_ts, period=period, seasonal=seasonal, robust=robust)
    result = stl.fit()
    return train_ts, result


def run_dual_stl_analysis(
    train_df: pd.DataFrame,
    target_col: str = "Target_AQI",
) -> Tuple[pd.Series, DecomposeResult, DecomposeResult]:
    """Fit both annual (period=365) and weekly (period=7) STL decompositions."""
    train_ts, res_annual = run_stl_decomposition(
        train_df, period=365, seasonal=13, robust=True, target_col=target_col
    )
    _, res_weekly = run_stl_decomposition(
        train_df, period=7, seasonal=7, robust=True, target_col=target_col
    )
    return train_ts, res_annual, res_weekly
