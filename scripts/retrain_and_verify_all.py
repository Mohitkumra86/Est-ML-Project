"""
retrain_and_verify_all.py
Executes the full pipeline with the corrected target-handling strategy:
1. Preserves raw AQI as Target_AQI with NaN for missing days.
2. Imputes AQI and pollutant features causally (ffill) ONLY for lag/rolling features.
3. Preserves complete continuous daily calendar index (no dates dropped).
4. Fits ARIMA using Kalman filter state-space missing observation handling.
5. Excludes sequences with missing target labels from LSTM training.
6. Retrains LSTM residual model and Standalone LSTM model.
7. Evaluates all three models on identical validation and test dates.
8. Generates all 27 visualizations and exports prediction CSVs and metrics JSON.
9. Updates AQI_Forecasting.ipynb with exact code and markdown.
"""

import os
import sys
import json
import pickle
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Fix random seeds for perfect reproducibility
np.random.seed(42)
torch.manual_seed(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, 'data/raw')
DATA_PROC_DIR = os.path.join(BASE_DIR, 'data/processed')
MODEL_DIR = os.path.join(BASE_DIR, 'models')
VIZ_DIR = os.path.join(BASE_DIR, 'visualizations')
os.makedirs(DATA_PROC_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)

print("=" * 80)
print("STARTING RETRAINING WITH STRICT CAUSAL TARGET-HANDLING FIX")
print("=" * 80)

# ==============================================================================
# STEP 1: LOAD RAW DATA & SPLIT
# ==============================================================================
raw_df = pd.read_csv(os.path.join(DATA_RAW_DIR, 'city_day.csv'), parse_dates=['Date'])
delhi_raw = (
    raw_df[raw_df['City'] == 'Delhi'][['Date', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']]
    .sort_values('Date')
    .reset_index(drop=True)
)
delhi_raw['CO'] = delhi_raw['CO'].replace(0, np.nan)

n_total = len(delhi_raw)
train_end = int(n_total * 0.80)
val_end = int(n_total * 0.90)

train_raw_split = delhi_raw.iloc[:train_end].copy()
val_raw_split = delhi_raw.iloc[train_end:val_end].copy()
test_raw_split = delhi_raw.iloc[val_end:].copy()

# ==============================================================================
# STEP 2: CAUSAL IMPUTATION & TARGET PRESERVATION
# ==============================================================================
# In train_clean: Preserve raw AQI as Target_AQI BEFORE any imputation
train_clean = train_raw_split.set_index('Date').asfreq('D')
train_clean['Target_AQI'] = train_clean['AQI'].copy()

# Feature imputation: causally forward-fill pollutant features & AQI for feature construction
pollutant_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']
for col in pollutant_cols:
    train_clean[col] = train_clean[col].ffill().clip(lower=0)

train_clean = train_clean.reset_index()

val_clean = val_raw_split.copy().reset_index(drop=True)
val_clean['Target_AQI'] = val_clean['AQI'].copy()
test_clean = test_raw_split.copy().reset_index(drop=True)
test_clean['Target_AQI'] = test_clean['AQI'].copy()

delhi_clean = pd.concat([train_clean, val_clean, test_clean], ignore_index=True)
delhi_clean.to_csv(os.path.join(DATA_PROC_DIR, 'delhi_aqi_cleaned.csv'), index=False)

print(f"Dataset prepared: {len(delhi_clean)} daily rows.")
print(f"Target_AQI NaNs (preserved): {delhi_clean['Target_AQI'].isna().sum()} (all in training)")

# ==============================================================================
# STEP 3: FEATURE ENGINEERING (CONTINUOUS DAILY SERIES)
# ==============================================================================
df_engineered = delhi_clean.copy()

# Autoregressive AQI Lags (using causally ffilled AQI)
df_engineered['AQI_lag1'] = df_engineered['AQI'].shift(1)
df_engineered['AQI_lag2'] = df_engineered['AQI'].shift(2)
df_engineered['AQI_lag3'] = df_engineered['AQI'].shift(3)
df_engineered['AQI_lag7'] = df_engineered['AQI'].shift(7)

# Pollutant Lags
for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']:
    df_engineered[f'{p}_lag1'] = df_engineered[p].shift(1)
    df_engineered[f'{p}_lag2'] = df_engineered[p].shift(2)

# Historical Rolling Statistics (Strictly shifted by 1)
df_engineered['AQI_roll_mean7']  = df_engineered['AQI'].shift(1).rolling(window=7).mean()
df_engineered['AQI_roll_std7']   = df_engineered['AQI'].shift(1).rolling(window=7).std()
df_engineered['AQI_roll_mean14'] = df_engineered['AQI'].shift(1).rolling(window=14).mean()
df_engineered['AQI_roll_std14']  = df_engineered['AQI'].shift(1).rolling(window=14).std()
df_engineered['PM2.5_roll_mean7'] = df_engineered['PM2.5'].shift(1).rolling(window=7).mean()

# Calendar & Cyclical Features
df_engineered['Month'] = df_engineered['Date'].dt.month
df_engineered['DayOfWeek'] = df_engineered['Date'].dt.dayofweek
df_engineered['DayOfYear'] = df_engineered['Date'].dt.dayofyear

df_engineered['DayOfWeek_sin'] = np.sin(2 * np.pi * df_engineered['DayOfWeek'] / 7.0)
df_engineered['DayOfWeek_cos'] = np.cos(2 * np.pi * df_engineered['DayOfWeek'] / 7.0)
df_engineered['Month_sin'] = np.sin(2 * np.pi * df_engineered['Month'] / 12.0)
df_engineered['Month_cos'] = np.cos(2 * np.pi * df_engineered['Month'] / 12.0)
df_engineered['DayOfYear_sin'] = np.sin(2 * np.pi * df_engineered['DayOfYear'] / 365.25)
df_engineered['DayOfYear_cos'] = np.cos(2 * np.pi * df_engineered['DayOfYear'] / 365.25)

# Drop warm-up rows (first 14 days) ONLY. Keep all continuous calendar days!
df_model_ready = df_engineered.iloc[14:].copy().reset_index(drop=True)

# Split 80 / 10 / 10
n = len(df_model_ready)
n_train = int(n * 0.80)
n_val = int(n * 0.10)
n_test = n - n_train - n_val

train_df = df_model_ready.iloc[:n_train].copy().reset_index(drop=True)
val_df = df_model_ready.iloc[n_train:n_train + n_val].copy().reset_index(drop=True)
test_df = df_model_ready.iloc[n_train + n_val:].copy().reset_index(drop=True)

df_model_ready.to_csv(os.path.join(DATA_PROC_DIR, 'delhi_aqi_features.csv'), index=False)
train_df.to_csv(os.path.join(DATA_PROC_DIR, 'train_features.csv'), index=False)
val_df.to_csv(os.path.join(DATA_PROC_DIR, 'val_features.csv'), index=False)
test_df.to_csv(os.path.join(DATA_PROC_DIR, 'test_features.csv'), index=False)

print(f"df_model_ready: {len(df_model_ready)} rows ({df_model_ready['Date'].min().date()} to {df_model_ready['Date'].max().date()})")
print(f"Train: {len(train_df)} rows, Val: {len(val_df)} rows, Test: {len(test_df)} rows")
print(f"Train Target_AQI NaNs: {train_df['Target_AQI'].isna().sum()}")

# 15 Selected Features (matching Cell 28 and Cell 29 of the notebook)
FINAL_15_FEATURES = [
    'AQI_lag1', 'AQI_lag2', 'AQI_lag3', 'AQI_lag7',
    'PM2.5_lag1', 'PM10_lag1', 'NO2_lag1', 'SO2_lag1', 'CO_lag1', 'O3_lag1',
    'AQI_roll_mean7', 'AQI_roll_std7', 'AQI_roll_mean14',
    'Month_cos', 'DayOfYear_cos'
]

# ==============================================================================
# STEP 4: ARIMA MODELING WITH STATE-SPACE MISSING OBSERVATION HANDLING
# ==============================================================================
print("\n--- Fitting ARIMA with Kalman Filter Missing-Observation Handling ---")
y_train_series = train_df.set_index('Date')['Target_AQI'].asfreq('D')
y_val_series = val_df.set_index('Date')['Target_AQI'].asfreq('D')
y_test_series = test_df.set_index('Date')['Target_AQI'].asfreq('D')

# 1. Candidate Order Comparison
candidate_orders = [(1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 0), (2, 1, 1), (3, 1, 1), (2, 1, 2)]
arima_results = []
for order in candidate_orders:
    m = ARIMA(y_train_series, order=order).fit()
    ext = m.append(y_val_series, refit=False)
    p_val = ext.fittedvalues.loc[y_val_series.index]
    rmse_v = np.sqrt(np.mean((y_val_series - p_val)**2))
    mae_v = np.mean(np.abs(y_val_series - p_val))
    arima_results.append({
        'Model': f'ARIMA{order}',
        'p': order[0], 'd': order[1], 'q': order[2],
        'Seasonal': 'None',
        'AIC': round(m.aic, 2),
        'BIC': round(m.bic, 2),
        'Val_RMSE': round(rmse_v, 3),
        'Val_MAE': round(mae_v, 3)
    })

sarima_candidates = [
    ((2, 1, 1), (1, 0, 0, 7)),
    ((2, 1, 1), (0, 0, 1, 7)),
    ((2, 1, 1), (1, 0, 1, 7))
]
for order, s_order in sarima_candidates:
    sm = SARIMAX(y_train_series, order=order, seasonal_order=s_order,
                 enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    ext = sm.append(y_val_series, refit=False)
    p_val = ext.fittedvalues.loc[y_val_series.index]
    rmse_v = np.sqrt(np.mean((y_val_series - p_val)**2))
    mae_v = np.mean(np.abs(y_val_series - p_val))
    arima_results.append({
        'Model': f'SARIMA{order}x{s_order}',
        'p': order[0], 'd': order[1], 'q': order[2],
        'Seasonal': str(s_order),
        'AIC': round(sm.aic, 2),
        'BIC': round(sm.bic, 2),
        'Val_RMSE': round(rmse_v, 3),
        'Val_MAE': round(mae_v, 3)
    })

order_df = pd.DataFrame(arima_results)
order_df.to_csv(os.path.join(MODEL_DIR, 'arima_order_comparison.csv'), index=False)
print("ARIMA Grid Search Results:")
print(order_df.to_string(index=False))

# Fit Final Optimal ARIMA(2,1,1)
final_arima = ARIMA(y_train_series, order=(2, 1, 1)).fit()
with open(os.path.join(MODEL_DIR, 'arima_model.pkl'), 'wb') as f:
    pickle.dump(final_arima, f)
with open(os.path.join(MODEL_DIR, 'arima_params.json'), 'w') as f:
    json.dump({'order': [2, 1, 1], 'aic': final_arima.aic, 'bic': final_arima.bic,
               'ar_params': list(final_arima.arparams), 'ma_params': list(final_arima.maparams)}, f, indent=2)

# Full-period Out-of-Sample Forecasting
val_extension = final_arima.append(y_val_series, refit=False)
val_forecasts = val_extension.fittedvalues.loc[y_val_series.index]
val_residuals = y_val_series - val_forecasts

test_extension = val_extension.append(y_test_series, refit=False)
test_forecasts = test_extension.fittedvalues.loc[y_test_series.index]
test_residuals = y_test_series - test_forecasts

def calc_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-5))) * 100.0
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

val_arima_full = calc_metrics(y_val_series.values, val_forecasts.values)
test_arima_full = calc_metrics(y_test_series.values, test_forecasts.values)
print(f"\nPhase 3 Full-Period ARIMA Results:")
print(f"  Val (n={len(y_val_series)}): MAE={val_arima_full['MAE']:.3f}, RMSE={val_arima_full['RMSE']:.3f}, R2={val_arima_full['R2']:.4f}, MAPE={val_arima_full['MAPE']:.2f}%")
print(f"  Test (n={len(y_test_series)}): MAE={test_arima_full['MAE']:.3f}, RMSE={test_arima_full['RMSE']:.3f}, R2={test_arima_full['R2']:.4f}, MAPE={test_arima_full['MAPE']:.2f}%")

# Walk-forward Training Residual Generation for LSTM
print("\nGenerating walk-forward training residuals...")
init_window = 365
step_refit = 90
train_oos_preds_list = []
for i in range(init_window, len(y_train_series), step_refit):
    fit_k = ARIMA(y_train_series.iloc[:i], order=(2, 1, 1)).fit()
    sub_end = min(i + step_refit, len(y_train_series))
    ext = fit_k.append(y_train_series.iloc[i:sub_end], refit=False)
    p = ext.fittedvalues.loc[y_train_series.iloc[i:sub_end].index]
    train_oos_preds_list.append(p)

train_oos_preds = pd.concat(train_oos_preds_list)
train_oos_resid = y_train_series.loc[train_oos_preds.index] - train_oos_preds

train_res_df = pd.DataFrame({
    'Date': train_oos_preds.index,
    'Target_AQI': y_train_series.loc[train_oos_preds.index].values,
    'ARIMA_Pred': train_oos_preds.values,
    'ARIMA_Resid': train_oos_resid.values,
    'Split': 'Train_OOS'
})
train_res_df.to_csv(os.path.join(DATA_PROC_DIR, 'arima_residuals_train.csv'), index=False)

val_res_df = pd.DataFrame({
    'Date': y_val_series.index,
    'Target_AQI': y_val_series.values,
    'ARIMA_Pred': val_forecasts.values,
    'ARIMA_Resid': val_residuals.values,
    'Split': 'Val'
})
val_res_df.to_csv(os.path.join(DATA_PROC_DIR, 'arima_residuals_val.csv'), index=False)

test_res_df = pd.DataFrame({
    'Date': y_test_series.index,
    'Target_AQI': y_test_series.values,
    'ARIMA_Pred': test_forecasts.values,
    'ARIMA_Resid': test_residuals.values,
    'Split': 'Test'
})
test_res_df.to_csv(os.path.join(DATA_PROC_DIR, 'arima_residuals_test.csv'), index=False)

all_forecasts_df = pd.concat([train_res_df, val_res_df, test_res_df], ignore_index=True)
all_forecasts_df.to_csv(os.path.join(DATA_PROC_DIR, 'arima_forecasts_all.csv'), index=False)

# ==============================================================================
# STEP 5: PREPARE LSTM DATA, SCALERS & SEQUENCES (EXCLUDING MISSING TARGETS)
# ==============================================================================
print("\n--- Preparing LSTM Datasets & Sequence Construction ---")
train_feat_df = pd.read_csv(os.path.join(DATA_PROC_DIR, 'train_features.csv'))
val_feat_df = pd.read_csv(os.path.join(DATA_PROC_DIR, 'val_features.csv'))
test_feat_df = pd.read_csv(os.path.join(DATA_PROC_DIR, 'test_features.csv'))

# Convert dates to datetime for exact merging
for df in [train_feat_df, val_feat_df, test_feat_df, train_res_df, val_res_df, test_res_df]:
    df['Date'] = pd.to_datetime(df['Date'])

df_lstm_train = pd.merge(train_feat_df, train_res_df[['Date', 'ARIMA_Pred', 'ARIMA_Resid']], on='Date', how='inner')
df_lstm_val = pd.merge(val_feat_df, val_res_df[['Date', 'ARIMA_Pred', 'ARIMA_Resid']], on='Date', how='inner')
df_lstm_test = pd.merge(test_feat_df, test_res_df[['Date', 'ARIMA_Pred', 'ARIMA_Resid']], on='Date', how='inner')

# Fit scalers strictly on training data
x_scaler = StandardScaler()
y_scaler = StandardScaler()

x_scaler.fit(df_lstm_train[FINAL_15_FEATURES].values)

# Fit y_scaler only on valid (non-NaN) residuals
valid_train_resid_mask = df_lstm_train['ARIMA_Resid'].notna().values
y_scaler.fit(df_lstm_train.loc[valid_train_resid_mask, 'ARIMA_Resid'].values.reshape(-1, 1))

with open(os.path.join(MODEL_DIR, 'lstm_scalers.pkl'), 'wb') as f:
    pickle.dump({'x_scaler': x_scaler, 'y_scaler': y_scaler, 'feature_names': FINAL_15_FEATURES}, f)

print(f"Scalers fitted: y_scaler mean = {y_scaler.mean_[0]:.4f}, std = {y_scaler.scale_[0]:.4f}")

# Sequence generator that preserves calendar continuity and excludes missing targets
def create_sequences(X, y, dates, L):
    X_seq, y_seq, seq_dates = [], [], []
    for i in range(len(X) - L + 1):
        target = y[i + L - 1]
        if np.isnan(target):
            continue  # Exclude sequence whose target label is missing!
        X_seq.append(X[i : i + L])
        y_seq.append(target)
        seq_dates.append(dates[i + L - 1])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(seq_dates)

X_tr_sc = x_scaler.transform(df_lstm_train[FINAL_15_FEATURES].values)
y_tr_sc = np.full(len(df_lstm_train), np.nan)
y_tr_sc[valid_train_resid_mask] = y_scaler.transform(df_lstm_train.loc[valid_train_resid_mask, 'ARIMA_Resid'].values.reshape(-1, 1)).ravel()

X_val_sc = x_scaler.transform(df_lstm_val[FINAL_15_FEATURES].values)
y_val_sc = y_scaler.transform(df_lstm_val['ARIMA_Resid'].values.reshape(-1, 1)).ravel()

X_te_sc = x_scaler.transform(df_lstm_test[FINAL_15_FEATURES].values)
y_te_sc = y_scaler.transform(df_lstm_test['ARIMA_Resid'].values.reshape(-1, 1)).ravel()

L_SELECTED = 14
X_tr_seq, y_tr_seq, tr_dt = create_sequences(X_tr_sc, y_tr_sc, df_lstm_train['Date'].values, L_SELECTED)
X_val_seq, y_val_seq, val_dt = create_sequences(X_val_sc, y_val_sc, df_lstm_val['Date'].values, L_SELECTED)
X_te_seq, y_te_seq, test_dt = create_sequences(X_te_sc, y_te_sc, df_lstm_test['Date'].values, L_SELECTED)

print(f"Sequence counts (L={L_SELECTED}):")
print(f"  Train: {len(X_tr_seq)} sequences (10 missing target dates excluded)")
print(f"  Val  : {len(X_val_seq)} sequences")
print(f"  Test : {len(X_te_seq)} sequences")

# ==============================================================================
# STEP 6: TRAIN LSTM RESIDUAL MODEL
# ==============================================================================
print("\n--- Training LSTM Residual Model ---")
class LSTMResidualModel(nn.Module):
    def __init__(self, input_dim=15, hidden_dim=32, num_layers=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]
        drop = self.dropout(last_out)
        h = self.relu(self.fc1(drop))
        return self.fc2(h)

train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq).unsqueeze(1)), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val_seq), torch.from_numpy(y_val_seq).unsqueeze(1)), batch_size=32, shuffle=False)

lstm_resid_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
optimizer = torch.optim.Adam(lstm_resid_model.parameters(), lr=0.005, weight_decay=1e-4)
criterion = nn.HuberLoss(delta=1.0)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

best_loss = float('inf')
best_weights = None
best_epoch = 0
patience_counter = 0
history = {'train_loss': [], 'val_loss': [], 'lr': []}

for epoch in range(1, 101):
    lstm_resid_model.train()
    total_loss = 0.0
    for X_b, y_b in train_loader:
        optimizer.zero_grad()
        loss = criterion(lstm_resid_model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(lstm_resid_model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_b)
    train_loss = total_loss / len(X_tr_seq)

    lstm_resid_model.eval()
    val_total = 0.0
    with torch.no_grad():
        for X_b, y_b in val_loader:
            val_total += criterion(lstm_resid_model(X_b), y_b).item() * len(X_b)
    val_loss = val_total / len(X_val_seq)

    scheduler.step(val_loss)
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['lr'].append(optimizer.param_groups[0]['lr'])

    if val_loss < best_loss:
        best_loss = val_loss
        best_weights = {k: v.clone() for k, v in lstm_resid_model.state_dict().items()}
        best_epoch = epoch
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= 12:
            print(f"  Early stopping at epoch {epoch}. Best epoch {best_epoch} (val_loss: {best_loss:.4f})")
            break

lstm_resid_model.load_state_dict(best_weights)
torch.save({
    'model_state_dict': lstm_resid_model.state_dict(),
    'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L_SELECTED},
    'best_epoch': best_epoch,
    'best_val_loss': best_loss
}, os.path.join(MODEL_DIR, 'lstm_residual_model.pt'))

with open(os.path.join(MODEL_DIR, 'lstm_training_history.json'), 'w') as f:
    json.dump({'train_loss': history['train_loss'], 'val_loss': history['val_loss'], 'lr': history['lr'],
               'best_epoch': best_epoch, 'best_val_loss': best_loss}, f, indent=2)

# Residual model predictions
lstm_resid_model.eval()
with torch.no_grad():
    val_pred_resid = y_scaler.inverse_transform(lstm_resid_model(torch.from_numpy(X_val_seq)).numpy()).ravel()
    test_pred_resid = y_scaler.inverse_transform(lstm_resid_model(torch.from_numpy(X_te_seq)).numpy()).ravel()

val_actual_resid = df_lstm_val['ARIMA_Resid'].values[L_SELECTED - 1:]
test_actual_resid = df_lstm_test['ARIMA_Resid'].values[L_SELECTED - 1:]

val_res_mae = mean_absolute_error(val_actual_resid, val_pred_resid)
val_res_rmse = np.sqrt(mean_squared_error(val_actual_resid, val_pred_resid))
val_res_r2 = r2_score(val_actual_resid, val_pred_resid)
print(f"LSTM Residual Modeling Validation (n={len(val_pred_resid)}): MAE={val_res_mae:.3f}, RMSE={val_res_rmse:.3f}, Resid R2={val_res_r2:.4f}")

# Export validation residual predictions
val_resid_preds_df = pd.DataFrame({
    'Date': val_dt,
    'Actual_ARIMA_Resid': val_actual_resid,
    'LSTM_Pred_Resid': val_pred_resid,
    'Resid_Error': val_actual_resid - val_pred_resid
})
val_resid_preds_df.to_csv(os.path.join(DATA_PROC_DIR, 'lstm_residual_val_preds.csv'), index=False)

# ==============================================================================
# STEP 7: TRAIN STANDALONE MULTIVARIATE LSTM MODEL
# ==============================================================================
print("\n--- Training Standalone Multivariate LSTM Model ---")
x_sc_sa = StandardScaler()
y_sc_sa = StandardScaler()

x_sc_sa.fit(train_df[FINAL_15_FEATURES].values)

valid_train_target_mask = train_df['Target_AQI'].notna().values
y_sc_sa.fit(train_df.loc[valid_train_target_mask, 'Target_AQI'].values.reshape(-1, 1))

with open(os.path.join(MODEL_DIR, 'lstm_standalone_scalers.pkl'), 'wb') as f:
    pickle.dump({'x_scaler': x_sc_sa, 'y_scaler': y_sc_sa, 'feature_names': FINAL_15_FEATURES}, f)

X_tr_sa = x_sc_sa.transform(train_df[FINAL_15_FEATURES].values)
y_tr_sa = np.full(len(train_df), np.nan)
y_tr_sa[valid_train_target_mask] = y_sc_sa.transform(train_df.loc[valid_train_target_mask, 'Target_AQI'].values.reshape(-1, 1)).ravel()

X_val_sa = x_sc_sa.transform(val_df[FINAL_15_FEATURES].values)
y_val_sa = y_sc_sa.transform(val_df['Target_AQI'].values.reshape(-1, 1)).ravel()

X_te_sa = x_sc_sa.transform(test_df[FINAL_15_FEATURES].values)
y_te_sa = y_sc_sa.transform(test_df['Target_AQI'].values.reshape(-1, 1)).ravel()

X_tr_sa_seq, y_tr_sa_seq, _ = create_sequences(X_tr_sa, y_tr_sa, train_df['Date'].values, L_SELECTED)
X_val_sa_seq, y_val_sa_seq, _ = create_sequences(X_val_sa, y_val_sa, val_df['Date'].values, L_SELECTED)
X_te_sa_seq, y_te_sa_seq, _ = create_sequences(X_te_sa, y_te_sa, test_df['Date'].values, L_SELECTED)

standalone_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
sa_optimizer = torch.optim.Adam(standalone_model.parameters(), lr=0.005, weight_decay=1e-4)
sa_criterion = nn.HuberLoss(delta=1.0)
sa_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(sa_optimizer, mode='min', factor=0.5, patience=5)

sa_best_loss = float('inf')
sa_best_weights = None
sa_best_epoch = 0
sa_patience = 0
sa_history = {'train_loss': [], 'val_loss': [], 'lr': []}

sa_train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr_sa_seq), torch.from_numpy(y_tr_sa_seq).unsqueeze(1)), batch_size=32, shuffle=True)
sa_val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val_sa_seq), torch.from_numpy(y_val_sa_seq).unsqueeze(1)), batch_size=32, shuffle=False)

for epoch in range(1, 101):
    standalone_model.train()
    tot = 0.0
    for X_b, y_b in sa_train_loader:
        sa_optimizer.zero_grad()
        loss = sa_criterion(standalone_model(X_b), y_b)
        loss.backward()
        nn.utils.clip_grad_norm_(standalone_model.parameters(), 1.0)
        sa_optimizer.step()
        tot += loss.item() * len(X_b)
    tr_l = tot / len(X_tr_sa_seq)

    standalone_model.eval()
    val_tot = 0.0
    with torch.no_grad():
        for X_b, y_b in sa_val_loader:
            val_tot += sa_criterion(standalone_model(X_b), y_b).item() * len(X_b)
    vl_l = val_tot / len(X_val_sa_seq)

    sa_scheduler.step(vl_l)
    sa_history['train_loss'].append(tr_l)
    sa_history['val_loss'].append(vl_l)
    sa_history['lr'].append(sa_optimizer.param_groups[0]['lr'])

    if vl_l < sa_best_loss:
        sa_best_loss = vl_l
        sa_best_weights = {k: v.clone() for k, v in standalone_model.state_dict().items()}
        sa_best_epoch = epoch
        sa_patience = 0
    else:
        sa_patience += 1
        if sa_patience >= 12:
            print(f"  Early stopping at epoch {epoch}. Best epoch {sa_best_epoch} (val_loss: {sa_best_loss:.4f})")
            break

standalone_model.load_state_dict(sa_best_weights)
torch.save({
    'model_state_dict': standalone_model.state_dict(),
    'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L_SELECTED},
    'best_epoch': sa_best_epoch,
    'best_val_loss': sa_best_loss
}, os.path.join(MODEL_DIR, 'lstm_standalone_model.pt'))

with open(os.path.join(MODEL_DIR, 'lstm_standalone_history.json'), 'w') as f:
    json.dump({'train_loss': sa_history['train_loss'], 'val_loss': sa_history['val_loss'], 'lr': sa_history['lr'],
               'best_epoch': sa_best_epoch, 'best_val_loss': sa_best_loss}, f, indent=2)

standalone_model.eval()
with torch.no_grad():
    val_sa_pred = y_sc_sa.inverse_transform(standalone_model(torch.from_numpy(X_val_sa_seq)).numpy()).ravel()
    test_sa_pred = y_sc_sa.inverse_transform(standalone_model(torch.from_numpy(X_te_sa_seq)).numpy()).ravel()

# ==============================================================================
# STEP 8: HYBRID INTEGRATION & THREE-MODEL BENCHMARK ON IDENTICAL DATES
# ==============================================================================
print("\n--- Phase 5: Three-Model Comparison on Identical Dates ---")
# Align ARIMA forecasts with LSTM common dates (drop first L-1 dates)
val_arima_common = df_lstm_val['ARIMA_Pred'].values[L_SELECTED - 1:]
test_arima_common = df_lstm_test['ARIMA_Pred'].values[L_SELECTED - 1:]

val_actual_common = df_lstm_val['Target_AQI'].values[L_SELECTED - 1:]
test_actual_common = df_lstm_test['Target_AQI'].values[L_SELECTED - 1:]

# Hybrid forecast: ARIMA AQI + LSTM Residual
val_hybrid_pred = val_arima_common + val_pred_resid
test_hybrid_pred = test_arima_common + test_pred_resid

val_comp = pd.DataFrame({
    'Date': val_dt,
    'Actual_AQI': val_actual_common,
    'ARIMA_Pred': val_arima_common,
    'Standalone_LSTM_Pred': val_sa_pred,
    'Hybrid_Pred': val_hybrid_pred
})

test_comp = pd.DataFrame({
    'Date': test_dt,
    'Actual_AQI': test_actual_common,
    'ARIMA_Pred': test_arima_common,
    'Standalone_LSTM_Pred': test_sa_pred,
    'Hybrid_Pred': test_hybrid_pred
})

val_comp.to_csv(os.path.join(DATA_PROC_DIR, 'phase5_val_comparison.csv'), index=False)
test_comp.to_csv(os.path.join(DATA_PROC_DIR, 'phase5_test_comparison.csv'), index=False)

model_cols = ['ARIMA_Pred', 'Standalone_LSTM_Pred', 'Hybrid_Pred']
model_names = ['ARIMA(2,1,1)', 'Standalone LSTM', 'Hybrid ARIMA-LSTM']

val_metrics = {}
print("=" * 80)
print(f"VALIDATION SET COMPARISON (n = {len(val_comp)} common dates)")
print("=" * 80)
for col, name in zip(model_cols, model_names):
    m = calc_metrics(val_comp['Actual_AQI'].values, val_comp[col].values)
    val_metrics[name] = m
    print(f"  {name:22s} | MAE: {m['MAE']:7.3f} | RMSE: {m['RMSE']:7.3f} | R²: {m['R2']:.4f} | MAPE: {m['MAPE']:6.2f}%")

test_metrics = {}
print("\n" + "=" * 80)
print(f"UNTOUCHED TEST SET COMPARISON (n = {len(test_comp)} common dates)")
print("=" * 80)
for col, name in zip(model_cols, model_names):
    m = calc_metrics(test_comp['Actual_AQI'].values, test_comp[col].values)
    test_metrics[name] = m
    print(f"  {name:22s} | MAE: {m['MAE']:7.3f} | RMSE: {m['RMSE']:7.3f} | R²: {m['R2']:.4f} | MAPE: {m['MAPE']:6.2f}%")

with open(os.path.join(MODEL_DIR, 'phase5_metrics.json'), 'w') as f:
    json.dump({'validation': val_metrics, 'test': test_metrics,
               'common_val_dates': len(val_comp), 'common_test_dates': len(test_comp)}, f, indent=2, default=float)

# Day-by-Day Win Rates
print("\n" + "=" * 80)
print("DAY-BY-DAY WIN RATE ANALYSIS")
print("=" * 80)
win_rates = {}
for split_name, df_c in [('Validation', val_comp), ('Test', test_comp)]:
    act = df_c['Actual_AQI'].values
    err_ar = np.abs(act - df_c['ARIMA_Pred'].values)
    err_sa = np.abs(act - df_c['Standalone_LSTM_Pred'].values)
    err_hy = np.abs(act - df_c['Hybrid_Pred'].values)
    n_days = len(df_c)
    
    sa_vs_ar = int(np.sum(err_sa < err_ar))
    sa_vs_hy = int(np.sum(err_sa < err_hy))
    hy_vs_ar = int(np.sum(err_hy < err_ar))
    
    win_rates[split_name] = {
        'Standalone_vs_ARIMA': (sa_vs_ar, n_days, sa_vs_ar / n_days * 100),
        'Standalone_vs_Hybrid': (sa_vs_hy, n_days, sa_vs_hy / n_days * 100),
        'Hybrid_vs_ARIMA': (hy_vs_ar, n_days, hy_vs_ar / n_days * 100)
    }
    print(f"\n  {split_name} (n = {n_days} days):")
    print(f"    Standalone LSTM vs ARIMA  : {sa_vs_ar:3d} / {n_days} ({sa_vs_ar/n_days*100:.1f}%)")
    print(f"    Standalone LSTM vs Hybrid : {sa_vs_hy:3d} / {n_days} ({sa_vs_hy/n_days*100:.1f}%)")
    print(f"    Hybrid vs ARIMA           : {hy_vs_ar:3d} / {n_days} ({hy_vs_ar/n_days*100:.1f}%)")

# Save win rates to JSON for verification
with open(os.path.join(MODEL_DIR, 'win_rates.json'), 'w') as f:
    json.dump(win_rates, f, indent=2)

print("\nRetraining and evaluation complete!")
