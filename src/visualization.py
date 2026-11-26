"""Publication-quality matplotlib/seaborn visualizations for STL, ARIMA, LSTM, and Hybrid models."""

import os
from typing import Dict, List

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import DecomposeResult


def plot_stl_decomposition(
    res_stl: DecomposeResult,
    index: pd.DatetimeIndex,
    title: str,
    seasonal_label: str,
    filename: str,
    save_dir: str,
    date_format: str = "%b %Y",
    month_interval: int = 6,
) -> str:
    """Plot 4-panel STL decomposition (Observed, Trend, Seasonal, Residual)."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(16, 11), sharex=True)
    axes[0].plot(index, res_stl.observed.loc[index], color="#2c3e50", linewidth=1)
    axes[0].set_ylabel("Observed AQI")
    axes[0].set_title(title, fontsize=13)

    axes[1].plot(index, res_stl.trend.loc[index], color="#e74c3c", linewidth=2)
    axes[1].set_ylabel("Trend Component")

    axes[2].plot(index, res_stl.seasonal.loc[index], color="#27ae60", linewidth=1.5)
    axes[2].set_ylabel(seasonal_label)

    axes[3].scatter(index, res_stl.resid.loc[index], color="#8e44ad", s=8, alpha=0.6)
    axes[3].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[3].set_ylabel("Residual (Irregular)")
    axes[3].set_xlabel("Date")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter(date_format))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=month_interval))
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path = os.path.join(save_dir, filename)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_acf_pacf_diagnostics(y_train_diff: pd.Series, save_dir: str, lags: int = 40) -> str:
    """Plot ACF and PACF on first-differenced training AQI series."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    plot_acf(y_train_diff, lags=lags, ax=axes[0], color="#2980b9")
    axes[0].set_title("ACF — First-Differenced Training AQI (d=1)", fontsize=12)
    plot_pacf(y_train_diff, lags=lags, ax=axes[1], color="#8e44ad")
    axes[1].set_title("PACF — First-Differenced Training AQI (d=1)", fontsize=12)
    plt.tight_layout()
    out_path = os.path.join(save_dir, "18_acf_pacf_diagnostics.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_arima_actual_vs_predicted(
    y_val: pd.Series,
    val_forecasts: pd.Series,
    y_test: pd.Series,
    test_forecasts: pd.Series,
    save_dir: str,
) -> str:
    """Plot out-of-sample ARIMA actual vs predicted AQI on validation and test windows."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    axes[0].plot(y_val.index, y_val.values, label="Actual AQI", color="#2c3e50", lw=1.8)
    axes[0].plot(val_forecasts.index, val_forecasts.values, label="ARIMA(2,1,1) Forecast", color="#e67e22", lw=1.5, ls="--")
    axes[0].set_title("ARIMA(2,1,1) — Validation Period Actual vs Predicted", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("AQI")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(y_test.index, y_test.values, label="Actual AQI", color="#2c3e50", lw=1.8)
    axes[1].plot(test_forecasts.index, test_forecasts.values, label="ARIMA(2,1,1) Forecast", color="#3498db", lw=1.5, ls="--")
    axes[1].set_title("ARIMA(2,1,1) — Untouched Test Period Actual vs Predicted", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("AQI")
    axes[1].set_xlabel("Date")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "19_arima_actual_vs_predicted.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


def plot_lstm_training_history(
    history: Dict[str, List[float]],
    best_epoch: int,
    seq_len: int,
    save_dir: str,
) -> str:
    """Plot LSTM training/validation Huber loss and learning rate schedule."""
    os.makedirs(save_dir, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(10, 5))
    epochs_range = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs_range, history["train_loss"], label="Training Loss (Huber)", color="#2980b9", lw=2)
    ax1.plot(epochs_range, history["val_loss"], label="Validation Loss (Huber)", color="#e74c3c", lw=2)
    ax1.axvline(best_epoch, color="#27ae60", linestyle="--", label=f"Best Checkpoint (Epoch {best_epoch})")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Huber Loss (Scaled Space)", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2 = ax1.twinx()
    ax2.plot(epochs_range, history["lr"], color="#8e44ad", linestyle=":", label="Learning Rate", alpha=0.7)
    ax2.set_ylabel("Learning Rate", color="#8e44ad", fontsize=12)
    ax2.tick_params(axis="y", labelcolor="#8e44ad")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.title(
        f"Phase 4: LSTM Residual Model Training History (L={seq_len}, Hidden=32, Dropout=0.2)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = os.path.join(save_dir, "22_lstm_training_history.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_lstm_residual_predictions(
    val_preds_df: pd.DataFrame,
    val_mae: float,
    val_rmse: float,
    val_r2: float,
    save_dir: str,
) -> str:
    """Plot actual vs LSTM-predicted ARIMA residuals and residual error histogram."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [2, 1]})

    ax_ts = axes[0]
    date_dt = pd.to_datetime(val_preds_df["Date"])
    ax_ts.plot(date_dt, val_preds_df["Actual_ARIMA_Resid"], label="Actual ARIMA Residual ($e_t$)", color="#2c3e50", alpha=0.7, lw=1.5)
    ax_ts.plot(date_dt, val_preds_df["LSTM_Pred_Resid"], label=r"LSTM Predicted Residual ($\hat{e}_t$)", color="#e67e22", lw=2.0)
    ax_ts.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax_ts.set_title(f"Validation Period: Actual vs. LSTM-Predicted ARIMA Residuals (MAE={val_mae:.2f}, RMSE={val_rmse:.2f}, R²={val_r2:.3f})", fontsize=12, fontweight="bold")
    ax_ts.set_ylabel("Residual ($e_t$)", fontsize=11)
    ax_ts.legend(loc="upper right")
    ax_ts.grid(True, linestyle="--", alpha=0.5)

    ax_hist = axes[1]
    errors = val_preds_df["Residual_Modeling_Error"]
    sns.histplot(errors, bins=30, kde=True, ax=ax_hist, color="#16a085", edgecolor="black")
    ax_hist.axvline(0, color="red", linestyle="--", lw=1.5, label="Zero Error")
    ax_hist.axvline(errors.mean(), color="blue", linestyle=":", lw=1.5, label=f"Mean Error ({errors.mean():.2f})")
    ax_hist.set_title(r"LSTM Residual Modeling Error Distribution ($e_t - \hat{e}_t$)", fontsize=12, fontweight="bold")
    ax_hist.set_xlabel("Modeling Error", fontsize=11)
    ax_hist.set_ylabel("Frequency / Density", fontsize=11)
    ax_hist.legend(loc="upper right")
    ax_hist.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "23_lstm_residual_predictions.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_three_model_test_comparison(
    test_comp: pd.DataFrame,
    test_metrics: Dict[str, Dict[str, float]],
    save_dir: str,
) -> str:
    """Plot actual vs predicted AQI and absolute error trajectories across all three models."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={"height_ratios": [2.2, 1]}, sharex=True)
    t_dates = pd.to_datetime(test_comp["Date"])

    ax1 = axes[0]
    ax1.plot(t_dates, test_comp["Actual_AQI"], label="Actual AQI", color="#2c3e50", lw=2.0, alpha=0.9)
    ax1.plot(t_dates, test_comp["ARIMA_Pred"], label=f'ARIMA(2,1,1) (RMSE={test_metrics["ARIMA(2,1,1)"]["RMSE"]:.1f})', color="#3498db", lw=1.3, alpha=0.8, ls="--")
    ax1.plot(t_dates, test_comp["Standalone_LSTM_Pred"], label=f'Standalone LSTM (RMSE={test_metrics["Standalone LSTM"]["RMSE"]:.1f})', color="#e67e22", lw=1.3, alpha=0.8, ls="-.")
    ax1.plot(t_dates, test_comp["Hybrid_Pred"], label=f'Hybrid ARIMA-LSTM (RMSE={test_metrics["Hybrid ARIMA-LSTM"]["RMSE"]:.1f})', color="#e74c3c", lw=2.0)
    ax1.set_title("Phase 5: Actual vs Predicted AQI — Untouched Test Period (All 3 Models)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Daily AQI", fontsize=12)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = axes[1]
    ax2.plot(t_dates, np.abs(test_comp["Actual_AQI"] - test_comp["ARIMA_Pred"]), label="ARIMA |Error|", color="#3498db", lw=1.0, alpha=0.6)
    ax2.plot(t_dates, np.abs(test_comp["Actual_AQI"] - test_comp["Standalone_LSTM_Pred"]), label="Standalone LSTM |Error|", color="#e67e22", lw=1.0, alpha=0.6)
    ax2.plot(t_dates, np.abs(test_comp["Actual_AQI"] - test_comp["Hybrid_Pred"]), label="Hybrid |Error|", color="#e74c3c", lw=1.5, alpha=0.85)
    ax2.set_ylabel("|Forecast Error| (AQI)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path = os.path.join(save_dir, "24_three_model_test_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_model_performance_comparison(
    val_metrics: Dict[str, Dict[str, float]],
    test_metrics: Dict[str, Dict[str, float]],
    save_dir: str,
) -> str:
    """Plot side-by-side grouped bar charts for MAE, RMSE, R2, and MAPE (Val vs Test)."""
    os.makedirs(save_dir, exist_ok=True)
    model_names = ["ARIMA(2,1,1)", "Standalone LSTM", "Hybrid ARIMA-LSTM"]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    metric_keys = ["MAE", "RMSE", "R2", "MAPE"]
    metric_titles = ["MAE (AQI) ↓", "RMSE (AQI) ↓", "R² Score ↑", "MAPE (%) ↓"]
    colors = ["#3498db", "#e67e22", "#e74c3c"]
    x = np.arange(3)
    w = 0.35

    for idx, (mk, mt) in enumerate(zip(metric_keys, metric_titles)):
        ax = axes[idx]
        vv = [val_metrics[n][mk] for n in model_names]
        tv = [test_metrics[n][mk] for n in model_names]
        b1 = ax.bar(x - w / 2, vv, w, label="Validation", alpha=0.8, color=colors)
        b2 = ax.bar(x + w / 2, tv, w, label="Test", alpha=0.5, color=colors, edgecolor="black", linewidth=0.8)
        ax.set_title(mt, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["ARIMA", "LSTM\n(Standalone)", "Hybrid\nARIMA-LSTM"], fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for b in b1:
            ax.annotate(f"{b.get_height():.1f}", xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)
        for b in b2:
            ax.annotate(f"{b.get_height():.1f}", xy=(b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7)

    plt.suptitle("Phase 5: Three-Model Performance Comparison (Validation vs Untouched Test)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(save_dir, "25_model_performance_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_error_distributions(
    test_comp: pd.DataFrame,
    test_metrics: Dict[str, Dict[str, float]],
    save_dir: str,
) -> str:
    """Plot test error histograms and KDE curves across all three models."""
    os.makedirs(save_dir, exist_ok=True)
    model_cols = ["ARIMA_Pred", "Standalone_LSTM_Pred", "Hybrid_Pred"]
    model_names = ["ARIMA(2,1,1)", "Standalone LSTM", "Hybrid ARIMA-LSTM"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for idx, (col, name, color) in enumerate(zip(model_cols, model_names, ["#3498db", "#e67e22", "#e74c3c"])):
        ax = axes[idx]
        errs = test_comp["Actual_AQI"].values - test_comp[col].values
        sns.histplot(errs, bins=25, kde=True, ax=ax, color=color, edgecolor="black", alpha=0.7)
        ax.axvline(0, color="black", linestyle="--", lw=1.2)
        ax.axvline(np.mean(errs), color="red", linestyle=":", lw=1.5, label=f"Mean: {np.mean(errs):.1f}")
        ax.set_title(f"{name}\nTest RMSE={test_metrics[name]['RMSE']:.1f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Error (AQI units)", fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Phase 5: Test Set Forecast Error Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(save_dir, "26_error_distributions.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_hybrid_error_analysis(
    test_comp: pd.DataFrame,
    test_metrics: Dict[str, Dict[str, float]],
    save_dir: str,
) -> str:
    """Plot 4-panel hybrid error diagnostic scatter and cumulative absolute error comparison."""
    os.makedirs(save_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    hybrid_err = test_comp["Actual_AQI"].values - test_comp["Hybrid_Pred"].values
    arima_err = test_comp["Actual_AQI"].values - test_comp["ARIMA_Pred"].values
    standalone_err = test_comp["Actual_AQI"].values - test_comp["Standalone_LSTM_Pred"].values

    ax = axes[0, 0]
    ax.scatter(test_comp["Actual_AQI"], test_comp["Hybrid_Pred"], alpha=0.5, color="#e74c3c", s=20)
    lims = [
        min(test_comp["Actual_AQI"].min(), test_comp["Hybrid_Pred"].min()) - 10,
        max(test_comp["Actual_AQI"].max(), test_comp["Hybrid_Pred"].max()) + 10,
    ]
    ax.plot(lims, lims, "k--", lw=1.5, alpha=0.5, label="Perfect Prediction")
    ax.set_xlabel("Actual AQI")
    ax.set_ylabel("Hybrid Predicted AQI")
    ax.set_title(f'Hybrid: Actual vs Predicted (Test R²={test_metrics["Hybrid ARIMA-LSTM"]["R2"]:.3f})', fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[0, 1]
    ax.scatter(test_comp["Actual_AQI"], hybrid_err, alpha=0.5, color="#16a085", s=20)
    ax.axhline(0, color="black", linestyle="--", lw=1)
    ax.set_xlabel("Actual AQI")
    ax.set_ylabel("Hybrid Forecast Error")
    ax.set_title("Error vs Actual AQI (Heteroscedasticity Check)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    ax = axes[1, 0]
    ax.scatter(arima_err, hybrid_err, alpha=0.5, color="#8e44ad", s=20)
    ax.plot([-200, 200], [-200, 200], "k--", lw=1, alpha=0.5, label="No Improvement Line")
    ax.set_xlabel("ARIMA Forecast Error")
    ax.set_ylabel("Hybrid Forecast Error")
    ax.set_title("ARIMA vs Hybrid Errors (Below diagonal = Hybrid better)", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    hybrid_wins = int(np.sum(np.abs(hybrid_err) < np.abs(arima_err)))
    n_total = len(hybrid_err)

    ax = axes[1, 1]
    ax.plot(range(1, n_total + 1), np.cumsum(np.abs(arima_err)), label="ARIMA", color="#3498db", lw=1.5)
    ax.plot(range(1, n_total + 1), np.cumsum(np.abs(standalone_err)), label="Standalone LSTM", color="#e67e22", lw=1.5)
    ax.plot(range(1, n_total + 1), np.cumsum(np.abs(hybrid_err)), label="Hybrid", color="#e74c3c", lw=2.0)
    ax.set_xlabel("Test Day Index")
    ax.set_ylabel("Cumulative Absolute Error")
    ax.set_title(f"Cumulative Error (Hybrid wins {hybrid_wins}/{n_total} days vs ARIMA)", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle("Phase 5: Hybrid Prediction Error Analysis — Untouched Test Set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(save_dir, "27_hybrid_error_analysis.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path
