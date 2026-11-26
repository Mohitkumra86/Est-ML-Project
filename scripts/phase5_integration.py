#!/usr/bin/env python3
"""
Phase 5: Final Hybrid ARIMA-LSTM Integration and Three-Model Comparison.

This script:
1. Loads saved ARIMA forecasts and trained LSTM residual model
2. Generates hybrid predictions: Hybrid = ARIMA + LSTM_residual
3. Trains a standalone multivariate LSTM to predict AQI directly
4. Evaluates all three models on IDENTICAL validation and test dates
5. Generates visualizations 24–27
6. Saves all final artifacts
"""

import os, json, pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = '.'
DATA_PROC = os.path.join(BASE_DIR, 'data/processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
VIZ_DIR   = os.path.join(BASE_DIR, 'visualizations')

FEATURES = [
    'AQI_lag1', 'AQI_lag2', 'AQI_lag3', 'AQI_lag7',
    'PM2.5_lag1', 'PM10_lag1', 'NO2_lag1', 'SO2_lag1', 'CO_lag1', 'O3_lag1',
    'AQI_roll_mean7', 'AQI_roll_std7', 'AQI_roll_mean14',
    'Month_cos', 'DayOfYear_cos'
]
L = 14

# ── Helpers ────────────────────────────────────────────────────────────────
def create_sequences(X, y, dates, L):
    X_s, y_s, d_s = [], [], []
    for i in range(len(X) - L + 1):
        X_s.append(X[i:i+L])
        y_s.append(y[i+L-1])
        d_s.append(dates[i+L-1])
    return np.array(X_s, dtype=np.float32), np.array(y_s, dtype=np.float32), np.array(d_s)

class LSTMModel(nn.Module):
    def __init__(self, input_dim=15, hidden_dim=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        d = self.dropout(last)
        h = self.relu(self.fc1(d))
        return self.fc2(h)

def compute_metrics(actual, predicted, label=""):
    """Compute MAE, RMSE, R², MAPE on AQI values."""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    # MAPE: use max(|actual|, 1.0) as denominator to handle near-zero
    mape = np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1.0))) * 100
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

# ── 1. Load Data ───────────────────────────────────────────────────────────
print("=" * 80)
print("PHASE 5: HYBRID INTEGRATION & THREE-MODEL COMPARISON")
print("=" * 80)

tr_feat = pd.read_csv(f'{DATA_PROC}/train_features.csv')
val_feat = pd.read_csv(f'{DATA_PROC}/val_features.csv')
test_feat = pd.read_csv(f'{DATA_PROC}/test_features.csv')

tr_res = pd.read_csv(f'{DATA_PROC}/arima_residuals_train.csv')
val_res = pd.read_csv(f'{DATA_PROC}/arima_residuals_val.csv')
test_res = pd.read_csv(f'{DATA_PROC}/arima_residuals_test.csv')

df_tr  = pd.merge(tr_feat, tr_res[['Date','ARIMA_Pred','ARIMA_Resid']], on='Date', how='inner')
df_val = pd.merge(val_feat, val_res[['Date','ARIMA_Pred','ARIMA_Resid']], on='Date', how='inner')
df_test = pd.merge(test_feat, test_res[['Date','ARIMA_Pred','ARIMA_Resid']], on='Date', how='inner')

print(f"Train: {len(df_tr)} | Val: {len(df_val)} | Test: {len(df_test)}")

# ── 2. Generate Hybrid Predictions (ARIMA + LSTM Residual) ─────────────────
print("\n--- Generating Hybrid Predictions ---")

# Load saved residual LSTM model and scalers
with open(f'{MODEL_DIR}/lstm_scalers.pkl', 'rb') as f:
    saved_scalers = pickle.load(f)
x_sc_resid = saved_scalers['x_scaler']
y_sc_resid = saved_scalers['y_scaler']

ckpt = torch.load(f'{MODEL_DIR}/lstm_residual_model.pt', map_location='cpu', weights_only=False)
resid_model = LSTMModel(**{k: v for k, v in ckpt['model_config'].items() if k != 'sequence_length'})
resid_model.load_state_dict(ckpt['model_state_dict'])
resid_model.eval()

def get_hybrid_predictions(df, x_scaler, y_scaler, model, features, L):
    """Generate hybrid AQI predictions for a partition."""
    X_scaled = x_scaler.transform(df[features].values)
    y_resid_scaled = y_scaler.transform(df['ARIMA_Resid'].values.reshape(-1, 1))
    X_seq, y_seq, dates = create_sequences(X_scaled, y_resid_scaled, df['Date'].values, L)
    
    with torch.no_grad():
        pred_resid_scaled = model(torch.from_numpy(X_seq)).numpy()
        pred_resid = y_scaler.inverse_transform(pred_resid_scaled).ravel()
    
    # Get ARIMA predictions for the same dates
    date_to_arima = dict(zip(df['Date'].values, df['ARIMA_Pred'].values))
    date_to_actual = dict(zip(df['Date'].values, df['Target_AQI'].values))
    
    arima_preds = np.array([date_to_arima[d] for d in dates])
    actual_aqi = np.array([date_to_actual[d] for d in dates])
    
    hybrid_preds = arima_preds + pred_resid
    
    return pd.DataFrame({
        'Date': dates,
        'Actual_AQI': actual_aqi,
        'ARIMA_Pred': arima_preds,
        'LSTM_Resid_Pred': pred_resid,
        'Hybrid_Pred': hybrid_preds
    })

hybrid_val = get_hybrid_predictions(df_val, x_sc_resid, y_sc_resid, resid_model, FEATURES, L)
hybrid_test = get_hybrid_predictions(df_test, x_sc_resid, y_sc_resid, resid_model, FEATURES, L)

print(f"Hybrid Val predictions: {len(hybrid_val)} dates ({hybrid_val['Date'].iloc[0]} to {hybrid_val['Date'].iloc[-1]})")
print(f"Hybrid Test predictions: {len(hybrid_test)} dates ({hybrid_test['Date'].iloc[0]} to {hybrid_test['Date'].iloc[-1]})")

# ── 3. Train Standalone LSTM (Direct AQI Prediction) ──────────────────────
print("\n--- Training Standalone LSTM (Direct AQI Prediction) ---")

# Fit scalers on training data ONLY — separate from residual scalers
x_sc_direct = StandardScaler()
y_sc_direct = StandardScaler()

X_tr_direct = x_sc_direct.fit_transform(df_tr[FEATURES].values)
y_tr_direct = y_sc_direct.fit_transform(df_tr['Target_AQI'].values.reshape(-1, 1))

X_val_direct = x_sc_direct.transform(df_val[FEATURES].values)
y_val_direct = y_sc_direct.transform(df_val['Target_AQI'].values.reshape(-1, 1))

X_test_direct = x_sc_direct.transform(df_test[FEATURES].values)
y_test_direct = y_sc_direct.transform(df_test['Target_AQI'].values.reshape(-1, 1))

# Create sequences
X_tr_seq, y_tr_seq, tr_dates = create_sequences(X_tr_direct, y_tr_direct, df_tr['Date'].values, L)
X_v_seq, y_v_seq, v_dates = create_sequences(X_val_direct, y_val_direct, df_val['Date'].values, L)
X_te_seq, y_te_seq, te_dates = create_sequences(X_test_direct, y_test_direct, df_test['Date'].values, L)

print(f"Standalone LSTM sequences: Train={len(X_tr_seq)}, Val={len(X_v_seq)}, Test={len(X_te_seq)}")

train_loader = DataLoader(
    TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq)),
    batch_size=32, shuffle=True
)

# Same architecture as residual LSTM for fair comparison
torch.manual_seed(42)
np.random.seed(42)
standalone_model = LSTMModel(input_dim=15, hidden_dim=32, dropout=0.2)
criterion = nn.SmoothL1Loss()
optimizer = torch.optim.Adam(standalone_model.parameters(), lr=0.005, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

best_val_loss = float('inf')
best_weights = None
patience_counter = 0
best_epoch = 0
standalone_history = {'train_loss': [], 'val_loss': [], 'lr': []}

for epoch in range(1, 61):
    standalone_model.train()
    batch_losses = []
    for bx, by in train_loader:
        optimizer.zero_grad()
        pred = standalone_model(bx)
        loss = criterion(pred, by)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    
    standalone_model.eval()
    with torch.no_grad():
        v_pred = standalone_model(torch.from_numpy(X_v_seq))
        v_loss = criterion(v_pred, torch.from_numpy(y_v_seq)).item()
    
    lr_now = optimizer.param_groups[0]['lr']
    standalone_history['train_loss'].append(np.mean(batch_losses))
    standalone_history['val_loss'].append(v_loss)
    standalone_history['lr'].append(lr_now)
    
    scheduler.step(v_loss)
    
    if v_loss < best_val_loss:
        best_val_loss = v_loss
        best_weights = {k: v.clone() for k, v in standalone_model.state_dict().items()}
        best_epoch = epoch
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= 12:
            print(f"  Early stopping at epoch {epoch}. Best epoch: {best_epoch}, val_loss: {best_val_loss:.4f}")
            break

standalone_model.load_state_dict(best_weights)

# Save standalone model and scalers
torch.save({
    'model_state_dict': standalone_model.state_dict(),
    'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L},
    'best_epoch': best_epoch,
    'best_val_loss': best_val_loss
}, f'{MODEL_DIR}/lstm_standalone_model.pt')

with open(f'{MODEL_DIR}/lstm_standalone_scalers.pkl', 'wb') as f:
    pickle.dump({'x_scaler': x_sc_direct, 'y_scaler': y_sc_direct, 'feature_names': FEATURES}, f)

with open(f'{MODEL_DIR}/lstm_standalone_history.json', 'w') as f:
    json.dump({
        'train_loss': standalone_history['train_loss'],
        'val_loss': standalone_history['val_loss'],
        'lr': standalone_history['lr'],
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'sequence_length': L
    }, f, indent=2)

print(f"  Standalone LSTM saved. Best epoch: {best_epoch}, val_loss: {best_val_loss:.4f}")

# Generate standalone LSTM predictions
standalone_model.eval()
with torch.no_grad():
    val_pred_sc = standalone_model(torch.from_numpy(X_v_seq)).numpy()
    val_pred_aqi = y_sc_direct.inverse_transform(val_pred_sc).ravel()
    
    test_pred_sc = standalone_model(torch.from_numpy(X_te_seq)).numpy()
    test_pred_aqi = y_sc_direct.inverse_transform(test_pred_sc).ravel()

# ── 4. Align All Three Models on IDENTICAL Dates ──────────────────────────
print("\n--- Aligning Models on Identical Dates ---")

# Common dates = dates where all three models have predictions
# ARIMA has predictions for all 199 val / 200 test dates
# Both LSTMs (hybrid & standalone) have predictions for 186 val / 187 test dates
# Since both use L=14 on the same partitions, their dates are identical

# Verify date alignment
assert list(hybrid_val['Date']) == list(v_dates), "Val date mismatch between hybrid and standalone!"
assert list(hybrid_test['Date']) == list(te_dates), "Test date mismatch between hybrid and standalone!"

common_val_dates = list(v_dates)
common_test_dates = list(te_dates)

print(f"Common val dates:  {len(common_val_dates)} ({common_val_dates[0]} to {common_val_dates[-1]})")
print(f"Common test dates: {len(common_test_dates)} ({common_test_dates[0]} to {common_test_dates[-1]})")

# Get ARIMA predictions on the SAME common dates
arima_val_on_common = df_val[df_val['Date'].isin(set(common_val_dates))].sort_values('Date')
arima_test_on_common = df_test[df_test['Date'].isin(set(common_test_dates))].sort_values('Date')

# Build the unified comparison dataframe
val_comparison = pd.DataFrame({
    'Date': common_val_dates,
    'Actual_AQI': hybrid_val['Actual_AQI'].values,
    'ARIMA_Pred': hybrid_val['ARIMA_Pred'].values,
    'Standalone_LSTM_Pred': val_pred_aqi,
    'Hybrid_Pred': hybrid_val['Hybrid_Pred'].values
})

test_comparison = pd.DataFrame({
    'Date': common_test_dates,
    'Actual_AQI': hybrid_test['Actual_AQI'].values,
    'ARIMA_Pred': hybrid_test['ARIMA_Pred'].values,
    'Standalone_LSTM_Pred': test_pred_aqi,
    'Hybrid_Pred': hybrid_test['Hybrid_Pred'].values
})

# ── 5. Compute Metrics ────────────────────────────────────────────────────
print("\n" + "=" * 80)
print("VALIDATION SET COMPARISON (n = {}, identical dates)".format(len(val_comparison)))
print("=" * 80)

models = ['ARIMA_Pred', 'Standalone_LSTM_Pred', 'Hybrid_Pred']
model_labels = ['ARIMA(2,1,1)', 'Standalone LSTM', 'Hybrid ARIMA-LSTM']

val_metrics = {}
for col, label in zip(models, model_labels):
    m = compute_metrics(val_comparison['Actual_AQI'].values, val_comparison[col].values)
    val_metrics[label] = m
    print(f"  {label:22s} | MAE: {m['MAE']:7.3f} | RMSE: {m['RMSE']:7.3f} | R²: {m['R2']:.4f} | MAPE: {m['MAPE']:6.2f}%")

print("\n" + "=" * 80)
print("UNTOUCHED TEST SET COMPARISON (n = {}, identical dates)".format(len(test_comparison)))
print("=" * 80)

test_metrics = {}
for col, label in zip(models, model_labels):
    m = compute_metrics(test_comparison['Actual_AQI'].values, test_comparison[col].values)
    test_metrics[label] = m
    print(f"  {label:22s} | MAE: {m['MAE']:7.3f} | RMSE: {m['RMSE']:7.3f} | R²: {m['R2']:.4f} | MAPE: {m['MAPE']:6.2f}%")

# ── 6. Save Comparison CSVs ───────────────────────────────────────────────
val_comparison.to_csv(f'{DATA_PROC}/phase5_val_comparison.csv', index=False)
test_comparison.to_csv(f'{DATA_PROC}/phase5_test_comparison.csv', index=False)

metrics_summary = {
    'validation': val_metrics,
    'test': test_metrics,
    'common_val_dates': len(common_val_dates),
    'common_test_dates': len(common_test_dates),
}
with open(f'{MODEL_DIR}/phase5_metrics.json', 'w') as f:
    json.dump(metrics_summary, f, indent=2, default=float)

print(f"\nSaved: {DATA_PROC}/phase5_val_comparison.csv")
print(f"Saved: {DATA_PROC}/phase5_test_comparison.csv")
print(f"Saved: {MODEL_DIR}/phase5_metrics.json")

# ── 7. VISUALIZATION 24: Actual vs Predicted AQI (All 3 Models, Test Set) ─
print("\n--- Generating Visualizations ---")
fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [2, 1]})

test_comparison['Date_dt'] = pd.to_datetime(test_comparison['Date'])

ax = axes[0]
ax.plot(test_comparison['Date_dt'], test_comparison['Actual_AQI'], label='Actual AQI',
        color='#2c3e50', lw=2.0, alpha=0.9)
ax.plot(test_comparison['Date_dt'], test_comparison['ARIMA_Pred'], label=f'ARIMA(2,1,1) [RMSE={test_metrics["ARIMA(2,1,1)"]["RMSE"]:.1f}]',
        color='#3498db', lw=1.5, alpha=0.8, linestyle='--')
ax.plot(test_comparison['Date_dt'], test_comparison['Standalone_LSTM_Pred'], label=f'Standalone LSTM [RMSE={test_metrics["Standalone LSTM"]["RMSE"]:.1f}]',
        color='#e67e22', lw=1.5, alpha=0.8, linestyle='-.')
ax.plot(test_comparison['Date_dt'], test_comparison['Hybrid_Pred'], label=f'Hybrid ARIMA-LSTM [RMSE={test_metrics["Hybrid ARIMA-LSTM"]["RMSE"]:.1f}]',
        color='#e74c3c', lw=2.0, alpha=0.9)
ax.set_title('Phase 5: Three-Model AQI Forecast Comparison — Untouched Test Period', fontsize=14, fontweight='bold')
ax.set_ylabel('AQI (Air Quality Index)', fontsize=12)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.4)

# Error ribbons
ax2 = axes[1]
for col, label, color in zip(models, model_labels, ['#3498db', '#e67e22', '#e74c3c']):
    errors = test_comparison['Actual_AQI'].values - test_comparison[col].values
    ax2.plot(test_comparison['Date_dt'], errors, label=f'{label}', color=color, alpha=0.7, lw=1.2)
ax2.axhline(0, color='black', linestyle='-', lw=0.8)
ax2.set_title('Forecast Errors (Actual - Predicted)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Error (AQI units)', fontsize=12)
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig(f'{VIZ_DIR}/24_three_model_test_comparison.png', dpi=300)
plt.close()
print(f"Saved: {VIZ_DIR}/24_three_model_test_comparison.png")

# ── 8. VISUALIZATION 25: Model Performance Comparison Bar Chart ───────────
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
metric_names = ['MAE', 'RMSE', 'R2', 'MAPE']
metric_titles = ['MAE (↓ better)', 'RMSE (↓ better)', 'R² (↑ better)', 'MAPE % (↓ better)']
colors = ['#3498db', '#e67e22', '#e74c3c']

for idx, (mname, mtitle) in enumerate(zip(metric_names, metric_titles)):
    ax = axes[idx]
    val_vals = [val_metrics[ml][mname] for ml in model_labels]
    test_vals = [test_metrics[ml][mname] for ml in model_labels]
    
    x = np.arange(len(model_labels))
    width = 0.35
    bars1 = ax.bar(x - width/2, val_vals, width, label='Validation', alpha=0.8, color=[c for c in colors])
    bars2 = ax.bar(x + width/2, test_vals, width, label='Test', alpha=0.5, color=[c for c in colors], edgecolor='black', linewidth=0.8)
    
    ax.set_title(mtitle, fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['ARIMA', 'LSTM\n(Standalone)', 'Hybrid\nARIMA-LSTM'], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    # Add value labels
    for bar in bars1:
        ax.annotate(f'{bar.get_height():.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        ax.annotate(f'{bar.get_height():.1f}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=7)

plt.suptitle('Phase 5: Three-Model Performance Comparison (Validation vs Untouched Test)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIZ_DIR}/25_model_performance_comparison.png', dpi=300)
plt.close()
print(f"Saved: {VIZ_DIR}/25_model_performance_comparison.png")

# ── 9. VISUALIZATION 26: Residual Error Distribution ─────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, (col, label, color) in enumerate(zip(models, model_labels, ['#3498db', '#e67e22', '#e74c3c'])):
    ax = axes[idx]
    test_errors = test_comparison['Actual_AQI'].values - test_comparison[col].values
    sns.histplot(test_errors, bins=25, kde=True, ax=ax, color=color, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='black', linestyle='--', lw=1.2)
    ax.axvline(np.mean(test_errors), color='red', linestyle=':', lw=1.5, label=f'Mean: {np.mean(test_errors):.1f}')
    ax.set_title(f'{label}\nTest RMSE={test_metrics[label]["RMSE"]:.1f}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Error (AQI units)', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)

plt.suptitle('Phase 5: Test Set Forecast Error Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIZ_DIR}/26_error_distributions.png', dpi=300)
plt.close()
print(f"Saved: {VIZ_DIR}/26_error_distributions.png")

# ── 10. VISUALIZATION 27: Hybrid Prediction Error Analysis ───────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

test_hybrid_errors = test_comparison['Actual_AQI'].values - test_comparison['Hybrid_Pred'].values
test_arima_errors = test_comparison['Actual_AQI'].values - test_comparison['ARIMA_Pred'].values

# (a) Scatter: Actual vs Hybrid Predicted
ax = axes[0, 0]
ax.scatter(test_comparison['Actual_AQI'], test_comparison['Hybrid_Pred'], alpha=0.5, color='#e74c3c', s=20)
lims = [min(test_comparison['Actual_AQI'].min(), test_comparison['Hybrid_Pred'].min()) - 10,
        max(test_comparison['Actual_AQI'].max(), test_comparison['Hybrid_Pred'].max()) + 10]
ax.plot(lims, lims, 'k--', lw=1.5, alpha=0.5, label='Perfect Prediction')
ax.set_xlabel('Actual AQI', fontsize=11)
ax.set_ylabel('Hybrid Predicted AQI', fontsize=11)
ax.set_title(f'Hybrid: Actual vs Predicted (Test R²={test_metrics["Hybrid ARIMA-LSTM"]["R2"]:.3f})', fontsize=11, fontweight='bold')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)

# (b) Error vs Actual AQI (heteroscedasticity check)
ax = axes[0, 1]
ax.scatter(test_comparison['Actual_AQI'], test_hybrid_errors, alpha=0.5, color='#16a085', s=20)
ax.axhline(0, color='black', linestyle='--', lw=1)
ax.set_xlabel('Actual AQI', fontsize=11)
ax.set_ylabel('Hybrid Forecast Error', fontsize=11)
ax.set_title('Error vs Actual AQI (Heteroscedasticity Check)', fontsize=11, fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)

# (c) ARIMA Error vs Hybrid Error scatter
ax = axes[1, 0]
ax.scatter(test_arima_errors, test_hybrid_errors, alpha=0.5, color='#8e44ad', s=20)
ax.plot([-200, 200], [-200, 200], 'k--', lw=1, alpha=0.5, label='No Improvement')
ax.set_xlabel('ARIMA Forecast Error', fontsize=11)
ax.set_ylabel('Hybrid Forecast Error', fontsize=11)
ax.set_title('ARIMA vs Hybrid Errors (Points below diagonal = Hybrid better)', fontsize=11, fontweight='bold')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)

# Count how often hybrid beats ARIMA
hybrid_wins = np.sum(np.abs(test_hybrid_errors) < np.abs(test_arima_errors))
arima_wins = np.sum(np.abs(test_arima_errors) < np.abs(test_hybrid_errors))
ties = len(test_hybrid_errors) - hybrid_wins - arima_wins

# (d) Cumulative absolute error
ax = axes[1, 1]
sorted_idx = np.argsort(test_comparison['Date_dt'].values)
cum_arima = np.cumsum(np.abs(test_arima_errors[sorted_idx]))
cum_hybrid = np.cumsum(np.abs(test_hybrid_errors[sorted_idx]))
cum_standalone = np.cumsum(np.abs(test_comparison['Actual_AQI'].values[sorted_idx] - test_comparison['Standalone_LSTM_Pred'].values[sorted_idx]))

ax.plot(range(1, len(cum_arima)+1), cum_arima, label='ARIMA', color='#3498db', lw=1.5)
ax.plot(range(1, len(cum_standalone)+1), cum_standalone, label='Standalone LSTM', color='#e67e22', lw=1.5)
ax.plot(range(1, len(cum_hybrid)+1), cum_hybrid, label='Hybrid', color='#e74c3c', lw=2.0)
ax.set_xlabel('Test Day Index', fontsize=11)
ax.set_ylabel('Cumulative Absolute Error', fontsize=11)
ax.set_title(f'Cumulative Error (Hybrid wins {hybrid_wins}/{len(test_hybrid_errors)} days vs ARIMA)', fontsize=11, fontweight='bold')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.4)

plt.suptitle('Phase 5: Hybrid Prediction Error Analysis — Untouched Test Set', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{VIZ_DIR}/27_hybrid_error_analysis.png', dpi=300)
plt.close()
print(f"Saved: {VIZ_DIR}/27_hybrid_error_analysis.png")

# ── 11. Print Final Summary ───────────────────────────────────────────────
print("\n" + "=" * 80)
print("PHASE 5 FINAL RESULTS SUMMARY")
print("=" * 80)

print(f"\n{'':30s}  {'Validation (n='+str(len(val_comparison))+')':^30s}  {'Test (n='+str(len(test_comparison))+')':^30s}")
print(f"{'Model':30s}  {'MAE':>7s} {'RMSE':>7s} {'R²':>7s} {'MAPE%':>7s}  {'MAE':>7s} {'RMSE':>7s} {'R²':>7s} {'MAPE%':>7s}")
print("-" * 95)
for label in model_labels:
    vm = val_metrics[label]
    tm = test_metrics[label]
    print(f"{label:30s}  {vm['MAE']:7.2f} {vm['RMSE']:7.2f} {vm['R2']:7.4f} {vm['MAPE']:7.2f}  {tm['MAE']:7.2f} {tm['RMSE']:7.2f} {tm['R2']:7.4f} {tm['MAPE']:7.2f}")

print(f"\nHybrid vs ARIMA on test set:")
print(f"  Day-by-day: Hybrid wins {hybrid_wins}/{len(test_hybrid_errors)} days, ARIMA wins {arima_wins}, ties {ties}")

# Improvement percentages (test set)
arima_rmse = test_metrics['ARIMA(2,1,1)']['RMSE']
hybrid_rmse = test_metrics['Hybrid ARIMA-LSTM']['RMSE']
standalone_rmse = test_metrics['Standalone LSTM']['RMSE']

print(f"\n  ARIMA Test RMSE:      {arima_rmse:.3f}")
print(f"  Standalone LSTM RMSE: {standalone_rmse:.3f} ({(standalone_rmse - arima_rmse)/arima_rmse*100:+.2f}% vs ARIMA)")
print(f"  Hybrid RMSE:          {hybrid_rmse:.3f} ({(hybrid_rmse - arima_rmse)/arima_rmse*100:+.2f}% vs ARIMA)")

print("\n" + "=" * 80)
print("ALL PHASE 5 ARTIFACTS SAVED SUCCESSFULLY")
print("=" * 80)
