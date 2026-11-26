"""
regenerate_visualizations.py
Regenerates Visualizations 19–27 using the newly retrained model outputs,
ensuring all plots reflect the continuous daily calendar and state-space target-handling fix.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROC_DIR = os.path.join(BASE_DIR, 'data/processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
VIZ_DIR = os.path.join(BASE_DIR, 'visualizations')
os.makedirs(VIZ_DIR, exist_ok=True)

# Load comparison dataframes
val_comp = pd.read_csv(os.path.join(DATA_PROC_DIR, 'phase5_val_comparison.csv'), parse_dates=['Date'])
test_comp = pd.read_csv(os.path.join(DATA_PROC_DIR, 'phase5_test_comparison.csv'), parse_dates=['Date'])

with open(os.path.join(MODEL_DIR, 'phase5_metrics.json')) as f:
    metrics = json.load(f)

# VISUALIZATION 24: Actual vs Predicted AQI (Test Set, All 3 Models)
fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [2, 1]})

ax = axes[0]
ax.plot(test_comp['Date'], test_comp['Actual_AQI'], label='Actual AQI', color='#2c3e50', lw=2.0)
ax.plot(test_comp['Date'], test_comp['ARIMA_Pred'], label=f"ARIMA(2,1,1) (RMSE={metrics['test']['ARIMA(2,1,1)']['RMSE']:.2f}, R²={metrics['test']['ARIMA(2,1,1)']['R2']:.3f})",
        color='#e74c3c', linestyle='--', lw=1.5, alpha=0.85)
ax.plot(test_comp['Date'], test_comp['Standalone_LSTM_Pred'], label=f"Standalone LSTM (RMSE={metrics['test']['Standalone LSTM']['RMSE']:.2f}, R²={metrics['test']['Standalone LSTM']['R2']:.3f})",
        color='#27ae60', lw=2.0)
ax.plot(test_comp['Date'], test_comp['Hybrid_Pred'], label=f"Hybrid ARIMA-LSTM (RMSE={metrics['test']['Hybrid ARIMA-LSTM']['RMSE']:.2f}, R²={metrics['test']['Hybrid ARIMA-LSTM']['R2']:.3f})",
        color='#2980b9', linestyle='-.', lw=1.8, alpha=0.85)

ax.axvspan(pd.to_datetime('2020-03-24'), pd.to_datetime('2020-05-31'), color='yellow', alpha=0.15, label='COVID-19 National Lockdown Phase')
ax.set_title('Phase 5 Benchmark: Actual vs. Predicted Next-Day AQI (Untouched Test Period: 2019-12-28 to 2020-07-01)', fontsize=14, fontweight='bold')
ax.set_ylabel('AQI (Air Quality Index)', fontsize=12)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)

ax2 = axes[1]
ax2.plot(test_comp['Date'], test_comp['Actual_AQI'] - test_comp['ARIMA_Pred'], label='ARIMA Residual', color='#e74c3c', alpha=0.6, lw=1.2)
ax2.plot(test_comp['Date'], test_comp['Actual_AQI'] - test_comp['Standalone_LSTM_Pred'], label='Standalone LSTM Residual', color='#27ae60', alpha=0.8, lw=1.5)
ax2.plot(test_comp['Date'], test_comp['Actual_AQI'] - test_comp['Hybrid_Pred'], label='Hybrid Residual', color='#2980b9', alpha=0.7, lw=1.2)
ax2.axhline(0, color='black', linestyle='--', alpha=0.7)
ax2.set_title('Pointwise Prediction Residuals ($e_t = y_t - \\hat{y}_t$)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Residual Error', fontsize=12)
ax2.legend(loc='lower right', fontsize=9)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '24_three_model_test_comparison.png'), dpi=150)
plt.close()

# VISUALIZATION 25: Performance Comparison Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

models = ['ARIMA(2,1,1)', 'Standalone LSTM', 'Hybrid ARIMA-LSTM']
colors = ['#e74c3c', '#27ae60', '#2980b9']

for ax_idx, (split_name, key) in enumerate([('Validation Set (n=186)', 'validation'), ('Untouched Test Set (n=187)', 'test')]):
    ax = axes[ax_idx]
    x = np.arange(len(models))
    width = 0.35

    rmse_vals = [metrics[key][m]['RMSE'] for m in models]
    mae_vals = [metrics[key][m]['MAE'] for m in models]

    b1 = ax.bar(x - width/2, rmse_vals, width, label='RMSE', color='#34495e', alpha=0.85)
    b2 = ax.bar(x + width/2, mae_vals, width, label='MAE', color='#3498db', alpha=0.85)

    for bar in b1:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in b2:
        h = bar.get_height()
        ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_title(f'{split_name} — Error Metrics (AQI Units)', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10, fontweight='bold')
    ax.set_ylabel('Error (AQI Units)', fontsize=11)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '25_model_performance_comparison.png'), dpi=150)
plt.close()

# VISUALIZATION 26: Error Distributions
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (col, name, color) in enumerate(zip(['ARIMA_Pred', 'Standalone_LSTM_Pred', 'Hybrid_Pred'], models, colors)):
    ax = axes[i]
    res_val = val_comp['Actual_AQI'] - val_comp[col]
    res_test = test_comp['Actual_AQI'] - test_comp[col]

    sns.kdeplot(res_val, ax=ax, label=f'Validation (std={res_val.std():.2f})', color='#f39c12', lw=2)
    sns.kdeplot(res_test, ax=ax, label=f'Test (std={res_test.std():.2f})', color=color, lw=2.5)
    ax.axvline(0, color='gray', linestyle='--', alpha=0.7)
    ax.set_title(f'{name} Residual Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('Residual Error ($y_t - \\hat{y}_t$)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '26_error_distributions.png'), dpi=150)
plt.close()

# VISUALIZATION 27: Hybrid Error Analysis
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ax = axes[0]
ax.scatter(test_comp['ARIMA_Pred'], test_comp['Actual_AQI'], color='#e74c3c', alpha=0.5, label='ARIMA(2,1,1)')
ax.scatter(test_comp['Hybrid_Pred'], test_comp['Actual_AQI'], color='#2980b9', alpha=0.6, label='Hybrid ARIMA-LSTM')
ax.scatter(test_comp['Standalone_LSTM_Pred'], test_comp['Actual_AQI'], color='#27ae60', alpha=0.6, label='Standalone LSTM')
min_val = min(test_comp['Actual_AQI'].min(), test_comp['Standalone_LSTM_Pred'].min())
max_val = max(test_comp['Actual_AQI'].max(), test_comp['Standalone_LSTM_Pred'].max())
ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.8, label='1:1 Perfect Prediction')
ax.set_title('Test Set: Actual vs. Predicted AQI Scatter', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted AQI', fontsize=11)
ax.set_ylabel('Actual AQI', fontsize=11)
ax.legend(loc='upper left', fontsize=9)
ax.grid(True, alpha=0.3)

ax = axes[1]
err_arima = np.abs(test_comp['Actual_AQI'] - test_comp['ARIMA_Pred'])
err_sa = np.abs(test_comp['Actual_AQI'] - test_comp['Standalone_LSTM_Pred'])
err_hyb = np.abs(test_comp['Actual_AQI'] - test_comp['Hybrid_Pred'])

diff_sa_arima = err_arima - err_sa
diff_hyb_arima = err_arima - err_hyb

ax.hist(diff_sa_arima, bins=25, alpha=0.6, color='#27ae60', label=f'Standalone Advantage (Mean={diff_sa_arima.mean():.2f})')
ax.hist(diff_hyb_arima, bins=25, alpha=0.5, color='#2980b9', label=f'Hybrid Advantage (Mean={diff_hyb_arima.mean():.2f})')
ax.axvline(0, color='red', linestyle='--', lw=1.5, label='Zero Improvement Threshold')
ax.set_title('Absolute Error Reduction vs. ARIMA Baseline (Test Set)', fontsize=13, fontweight='bold')
ax.set_xlabel('Error Reduction: $|e_{\\text{ARIMA}}| - |e_{\\text{Model}}|$ (Higher is Better)', fontsize=11)
ax.set_ylabel('Frequency (Days)', fontsize=11)
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(VIZ_DIR, '27_hybrid_error_analysis.png'), dpi=150)
plt.close()

print("Visualizations 24–27 regenerated successfully!")
