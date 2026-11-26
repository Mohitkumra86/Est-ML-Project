"""Modular AQI forecasting package extracted from AQI_Forecasting.ipynb."""

from .arima_model import (
    evaluate_arima_candidates,
    fit_arima_model,
    forecast_arima_oos,
    generate_walkforward_residuals,
    run_stationarity_tests,
)
from .decomposition import run_dual_stl_analysis, run_stl_decomposition
from .evaluation import (
    compare_three_models,
    compute_aqi_metrics,
    compute_day_by_day_win_rates,
    evaluate_forecast,
)
from .feature_engineering import (
    FINAL_15_FEATURES,
    create_lag_and_rolling_features,
    rank_and_select_features,
    save_feature_splits,
    split_engineered_data,
)
from .hybrid_model import (
    generate_hybrid_predictions,
    train_and_predict_standalone_lstm,
)
from .lstm_model import (
    LSTMResidualModel,
    ablation_sequence_length,
    create_sequences,
    fit_and_save_scalers,
    predict_lstm,
    scale_target_preserving_nans,
    train_lstm_model,
)
from .preprocessing import (
    DEFAULT_FEATURES,
    POLLUTANT_COLS,
    audit_outliers_iqr,
    causal_imputation,
    check_temporal_continuity,
    filter_city_data,
    load_raw_data,
    split_and_clean_co,
)
from .visualization import (
    plot_acf_pacf_diagnostics,
    plot_arima_actual_vs_predicted,
    plot_error_distributions,
    plot_hybrid_error_analysis,
    plot_lstm_residual_predictions,
    plot_lstm_training_history,
    plot_model_performance_comparison,
    plot_stl_decomposition,
    plot_three_model_test_comparison,
)

__all__ = [
    "DEFAULT_FEATURES",
    "POLLUTANT_COLS",
    "FINAL_15_FEATURES",
    "load_raw_data",
    "filter_city_data",
    "check_temporal_continuity",
    "audit_outliers_iqr",
    "split_and_clean_co",
    "causal_imputation",
    "create_lag_and_rolling_features",
    "split_engineered_data",
    "rank_and_select_features",
    "save_feature_splits",
    "run_stl_decomposition",
    "run_dual_stl_analysis",
    "run_stationarity_tests",
    "evaluate_arima_candidates",
    "fit_arima_model",
    "forecast_arima_oos",
    "generate_walkforward_residuals",
    "LSTMResidualModel",
    "create_sequences",
    "fit_and_save_scalers",
    "scale_target_preserving_nans",
    "ablation_sequence_length",
    "train_lstm_model",
    "predict_lstm",
    "generate_hybrid_predictions",
    "train_and_predict_standalone_lstm",
    "evaluate_forecast",
    "compute_aqi_metrics",
    "compute_day_by_day_win_rates",
    "compare_three_models",
    "plot_stl_decomposition",
    "plot_acf_pacf_diagnostics",
    "plot_arima_actual_vs_predicted",
    "plot_lstm_training_history",
    "plot_lstm_residual_predictions",
    "plot_three_model_test_comparison",
    "plot_model_performance_comparison",
    "plot_error_distributions",
    "plot_hybrid_error_analysis",
]
