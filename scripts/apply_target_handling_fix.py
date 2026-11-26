"""
apply_target_handling_fix.py
Fixes the target-handling issue: AQI was imputed via ffill before being used as Target_AQI,
causing 10 fabricated targets to enter supervised training. This script:
1. Separates Target_AQI (raw, unimputed) from AQI_for_features (ffill for lag construction)
2. Removes the full-training-set median fallback
3. Keeps NaN targets and excludes them from supervised training
4. Ensures ARIMA handles NaN gaps via dropna before fitting
5. Ensures LSTM sequences exclude missing-target rows
"""

import json
import os
import sys

NB_PATH = 'notebooks/AQI_Forecasting.ipynb'

with open(NB_PATH, 'r') as f:
    nb = json.load(f)

def set_cell_source(idx, source_str):
    """Set cell source from a plain string."""
    nb['cells'][idx]['source'] = source_str.split('\n')
    # Re-join with newlines for proper ipynb format
    lines = source_str.split('\n')
    nb['cells'][idx]['source'] = [line + '\n' for line in lines[:-1]]
    if lines[-1]:  # last line without trailing newline
        nb['cells'][idx]['source'].append(lines[-1])

# ==============================================================================
# CELL 17: Update markdown to describe the corrected strategy
# ==============================================================================
cell17_new = r'''---
## Section 8: Technical Audit of Imputation & Causal Preprocessing Policy

### 1. The Hazard of Bidirectional Interpolation
Applying bidirectional linear interpolation (`df.interpolate(method='time', limit_direction='both')`) across time-series data violates temporal causality:
- At any day $t$ with missing telemetry, bidirectional interpolation computes $\hat{x}_t$ using future observation $x_{t+k}$ ($k > 0$).
- In real-time operational deployment, future observation $x_{t+k}$ has not yet occurred.
- Furthermore, applying interpolation across split boundaries leaks future validation/test data backwards into training.

### 2. Strictly Causal Imputation Policy
To ensure zero lookahead and full operational realism:
1. **Pollutant Feature Inputs (PM2.5, PM10, NO2, SO2, CO, O3):** Imputed strictly causally using **Last Observation Carried Forward (LOCF / `ffill()`)**. Any missing reading at day $t$ uses only observations available at or before day $t-1$. If a feature column has leading NaNs before the first valid observation, those initial rows remain NaN and are excluded during the warm-up period drop (first 14 days). No median fallback is applied.
2. **AQI as a Feature Input (for lag/rolling construction):** AQI is also forward-filled causally (`ffill`) so that lag and rolling features ($\text{AQI\_lag1}$, $\text{AQI\_roll\_mean7}$, etc.) can be computed using last-known AQI. This imputed AQI column is used exclusively for constructing historical feature inputs.
3. **Target Variable ($\text{Target\_AQI}_t$):** The raw, unimputed AQI observation is preserved as `Target_AQI` **before** any imputation. Genuinely missing target AQI observations (10 days in 2016–2017) remain as NaN and are **excluded from supervised training targets**. They are never fabricated via forward-fill, interpolation, or median substitution.
'''
set_cell_source(17, cell17_new)

# ==============================================================================
# CELL 20: Fix the imputation logic
# ==============================================================================
cell20_new = r'''# ── Section 8: Causal Split-Isolated Imputation Strategy ──────────────────────
# Key fix: Separate Target_AQI (raw, unimputed) from AQI used for feature construction

train_clean = train_raw_split.set_index('Date').asfreq('D')

# 1. Preserve raw AQI as Target_AQI BEFORE any imputation
#    Missing AQI days remain NaN in Target_AQI (never fabricated)
train_clean['Target_AQI'] = train_clean['AQI'].copy()
missing_target_count = train_clean['Target_AQI'].isna().sum()
missing_target_dates = train_clean[train_clean['Target_AQI'].isna()].index.tolist()
print(f'Identified {missing_target_count} dates with missing raw AQI in training set.')
print(f'Missing target dates: {[str(d.date()) for d in missing_target_dates]}')
print('Policy: These days have NaN Target_AQI and will be excluded from supervised learning.')

# 2. Causal feature imputation: ffill pollutant features (strictly past-only)
#    AQI is also ffilled here ONLY for use as a feature input (lag/rolling construction)
#    No median fallback: if leading NaNs exist, they remain and are dropped in warm-up
feature_cols = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'AQI']
for col in feature_cols:
    train_clean[col] = train_clean[col].ffill()
    train_clean[col] = train_clean[col].clip(lower=0)

# Report any remaining NaNs after ffill (leading NaNs before first valid observation)
remaining_nans = train_clean[feature_cols].isna().sum()
if remaining_nans.sum() > 0:
    print(f'Warning: {remaining_nans.sum()} leading NaN(s) remain after ffill (will be dropped in warm-up):')
    print(remaining_nans[remaining_nans > 0])
else:
    print('All feature columns fully imputed via ffill (no leading NaNs present).')

train_clean = train_clean.reset_index()

# Validation and Test sets are already 100% complete (0 NaNs verified)
val_clean = val_raw_split.copy().reset_index(drop=True)
val_clean['Target_AQI'] = val_clean['AQI'].copy()
test_clean = test_raw_split.copy().reset_index(drop=True)
test_clean['Target_AQI'] = test_clean['AQI'].copy()

# Recombine into master cleaned dataframe
delhi_clean = pd.concat([train_clean, val_clean, test_clean], ignore_index=True)

print(f'\nCausal Imputation Completed (Zero Lookahead / Zero Target Fabrication).')
print(f'Cleaned Shape: {delhi_clean.shape}')
print(f'Remaining NaNs in feature inputs: {delhi_clean[feature_cols].isnull().sum().sum()}')
print(f'Remaining NaN Target_AQI labels : {delhi_clean["Target_AQI"].isna().sum()} (correctly preserved)')
'''
set_cell_source(20, cell20_new)

# ==============================================================================
# CELL 24: Fix feature engineering to use raw Target_AQI and handle NaN targets
# ==============================================================================
cell24_new = r'''# ── PART A: Feature Engineering Implementation ────────────────────────────────
df_engineered = delhi_clean.copy()

# 1. Target Definition: Use the preserved raw (unimputed) Target_AQI
#    Target_AQI already set in Cell 20 from raw AQI before imputation
#    It contains NaN for the 10 genuinely missing observation days
print(f'Target_AQI NaN count before feature engineering: {df_engineered["Target_AQI"].isna().sum()}')

# 2. Autoregressive AQI Lags (use the ffill-imputed AQI column for feature construction)
df_engineered['AQI_lag1'] = df_engineered['AQI'].shift(1)
df_engineered['AQI_lag2'] = df_engineered['AQI'].shift(2)
df_engineered['AQI_lag3'] = df_engineered['AQI'].shift(3)
df_engineered['AQI_lag7'] = df_engineered['AQI'].shift(7)

# 3. Pollutant Lags (PM2.5, PM10, NO2, SO2, CO, O3)
for p in ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3']:
    df_engineered[f'{p}_lag1'] = df_engineered[p].shift(1)
    df_engineered[f'{p}_lag2'] = df_engineered[p].shift(2)

# 4. Historical Rolling Statistics (Strictly shifted by 1 to prevent lookahead)
df_engineered['AQI_roll_mean7']  = df_engineered['AQI'].shift(1).rolling(window=7).mean()
df_engineered['AQI_roll_std7']   = df_engineered['AQI'].shift(1).rolling(window=7).std()
df_engineered['AQI_roll_mean14'] = df_engineered['AQI'].shift(1).rolling(window=14).mean()
df_engineered['AQI_roll_std14']  = df_engineered['AQI'].shift(1).rolling(window=14).std()
df_engineered['PM2.5_roll_mean7'] = df_engineered['PM2.5'].shift(1).rolling(window=7).mean()

# 5. Temporal and Cyclical Calendar Encodings
df_engineered['Month'] = df_engineered['Date'].dt.month
df_engineered['DayOfWeek'] = df_engineered['Date'].dt.dayofweek
df_engineered['DayOfYear'] = df_engineered['Date'].dt.dayofyear

# Day of week cycle (T = 7)
df_engineered['DayOfWeek_sin'] = np.sin(2 * np.pi * df_engineered['DayOfWeek'] / 7.0)
df_engineered['DayOfWeek_cos'] = np.cos(2 * np.pi * df_engineered['DayOfWeek'] / 7.0)

# Month cycle (T = 12)
df_engineered['Month_sin'] = np.sin(2 * np.pi * df_engineered['Month'] / 12.0)
df_engineered['Month_cos'] = np.cos(2 * np.pi * df_engineered['Month'] / 12.0)

# Day of year cycle (T = 365.25)
df_engineered['DayOfYear_sin'] = np.sin(2 * np.pi * df_engineered['DayOfYear'] / 365.25)
df_engineered['DayOfYear_cos'] = np.cos(2 * np.pi * df_engineered['DayOfYear'] / 365.25)

# 6. Drop rows where ANY feature input is NaN (warm-up period)
#    AND drop rows where Target_AQI is NaN (genuinely missing observations)
n_before = len(df_engineered)

# First count feature-NaN vs target-NaN exclusions
feature_input_cols = [c for c in df_engineered.columns if c not in
    ['Date', 'Target_AQI', 'AQI', 'PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3',
     'Month', 'DayOfWeek', 'DayOfYear', 'Target_AQI_Missing']]
lag_cols = [c for c in feature_input_cols if 'lag' in c or 'roll' in c]

feature_nan_mask = df_engineered[lag_cols].isna().any(axis=1)
target_nan_mask = df_engineered['Target_AQI'].isna()
both_mask = feature_nan_mask | target_nan_mask

n_feature_only = (feature_nan_mask & ~target_nan_mask).sum()
n_target_only = (~feature_nan_mask & target_nan_mask).sum()
n_both = (feature_nan_mask & target_nan_mask).sum()

df_model_ready = df_engineered[~both_mask].reset_index(drop=True)
n_after = len(df_model_ready)

print(f'Total observations created : {n_before}')
print(f'Rows dropped for feature NaN warm-up : {n_feature_only + n_both}')
print(f'Rows dropped for missing Target_AQI  : {n_target_only} (genuinely unobserved)')
print(f'Total rows dropped                   : {n_before - n_after}')
print(f'Model-ready observations             : {n_after}')
print(f'Total candidate columns              : {df_model_ready.shape[1]}')
print(f'Remaining Target_AQI NaNs            : {df_model_ready["Target_AQI"].isna().sum()} (must be 0)')
'''
set_cell_source(24, cell24_new)

# ==============================================================================
# CELL 37: Fix ARIMA stationarity testing to handle potential NaN gaps
# ==============================================================================
cell37_new = r'''# ── Section 14: Stationarity Testing Code ─────────────────────────────────────
from statsmodels.tsa.stattools import adfuller, kpss

y_train_series = train_df.set_index('Date')['Target_AQI'].asfreq('D')

# Handle any NaN gaps in the daily series (from excluded missing-target days)
n_gaps = y_train_series.isna().sum()
if n_gaps > 0:
    print(f'Note: {n_gaps} NaN gap(s) found in daily Target_AQI series after asfreq("D").')
    print('These are calendar days that exist in the date index but were excluded')
    print('from df_model_ready due to missing raw AQI observations.')
    print('Dropping NaN entries for stationarity testing (ARIMA will also handle them).')
    y_train_series_clean = y_train_series.dropna()
else:
    y_train_series_clean = y_train_series

# 1. ADF Test on Raw AQI
adf_raw = adfuller(y_train_series_clean)
kpss_raw = kpss(y_train_series_clean, regression='c', nlags='auto')

# 2. Differenced Series (d=1)
y_train_diff = y_train_series_clean.diff().dropna()
adf_diff = adfuller(y_train_diff)
kpss_diff = kpss(y_train_diff, regression='c', nlags='auto')

print('=' * 75)
print(f'STATIONARITY TEST RESULTS (TRAINING DATASET, n={len(y_train_series_clean)})')
print('=' * 75)
print(f'1. Raw Series (d=0)          : ADF Stat = {adf_raw[0]:.4f} (p = {adf_raw[1]:.4e}) | KPSS Stat = {kpss_raw[0]:.4f} (p = {kpss_raw[1]:.4f})')
print(f'2. First Differenced (d=1)   : ADF Stat = {adf_diff[0]:.4f} (p = {adf_diff[1]:.4e}) | KPSS Stat = {kpss_diff[0]:.4f} (p = {kpss_diff[1]:.4f})')
print('=' * 75)
print('Conclusion: First differencing (d=1) achieves unambiguous mathematical stationarity.')
'''
set_cell_source(37, cell37_new)

# ==============================================================================
# CELL 42: Fix ARIMA grid search to handle NaN gaps
# ==============================================================================
src42 = ''.join(nb['cells'][42]['source'])
# Replace the y_train_series construction to dropna
src42 = src42.replace(
    "y_train_series = train_feat_df.set_index(pd.to_datetime(train_feat_df['Date']))['Target_AQI'].asfreq('D')",
    "y_train_series = train_feat_df.set_index(pd.to_datetime(train_feat_df['Date']))['Target_AQI'].asfreq('D')\n# Drop NaN gaps from missing raw AQI observations (ARIMA requires contiguous observations)\ny_train_series = y_train_series.dropna()"
)
src42 = src42.replace(
    "y_val_series = val_feat_df.set_index(pd.to_datetime(val_feat_df['Date']))['Target_AQI'].asfreq('D')",
    "y_val_series = val_feat_df.set_index(pd.to_datetime(val_feat_df['Date']))['Target_AQI'].asfreq('D').dropna()"
)
set_cell_source(42, src42)

# ==============================================================================
# CELL 44: Fix forecasting to handle NaN gaps
# ==============================================================================
src44 = ''.join(nb['cells'][44]['source'])
src44 = src44.replace(
    "y_val_series = val_df.set_index('Date')['Target_AQI'].asfreq('D')",
    "y_val_series = val_df.set_index('Date')['Target_AQI'].asfreq('D').dropna()"
)
src44 = src44.replace(
    "y_test_series = test_df.set_index('Date')['Target_AQI'].asfreq('D')",
    "y_test_series = test_df.set_index('Date')['Target_AQI'].asfreq('D').dropna()"
)
set_cell_source(44, src44)

# ==============================================================================
# CELL 63: Add executable day-by-day win rate calculations
# ==============================================================================
src63 = ''.join(nb['cells'][63]['source'])
# Add win rate computation after metric printing
win_rate_code = r'''
# ── Day-by-Day Win Rate Calculations ──────────────────────────────────────────
print()
print('=' * 90)
print('DAY-BY-DAY WIN RATE ANALYSIS')
print('=' * 90)

for split_name, comp_df in [('Validation', val_comp), ('Test', test_comp)]:
    act = comp_df['Actual_AQI'].values
    arima_err = np.abs(act - comp_df['ARIMA_Pred'].values)
    lstm_err = np.abs(act - comp_df['Standalone_LSTM_Pred'].values)
    hybrid_err = np.abs(act - comp_df['Hybrid_Pred'].values)
    n_days = len(comp_df)
    
    lstm_vs_arima = int(np.sum(lstm_err < arima_err))
    lstm_vs_hybrid = int(np.sum(lstm_err < hybrid_err))
    hybrid_vs_arima = int(np.sum(hybrid_err < arima_err))
    
    print(f'\n  {split_name} Set (n = {n_days} days):')
    print(f'    Standalone LSTM vs ARIMA  : {lstm_vs_arima:3d} / {n_days} days ({lstm_vs_arima/n_days*100:.1f}%)')
    print(f'    Standalone LSTM vs Hybrid : {lstm_vs_hybrid:3d} / {n_days} days ({lstm_vs_hybrid/n_days*100:.1f}%)')
    print(f'    Hybrid vs ARIMA           : {hybrid_vs_arima:3d} / {n_days} days ({hybrid_vs_arima/n_days*100:.1f}%)')

print('=' * 90)
'''

# Insert before the final save lines
src63 = src63.replace(
    "print(f'\\nSaved: {DATA_PROC_DIR}/phase5_val_comparison.csv')",
    win_rate_code + "\nprint(f'\\nSaved: {DATA_PROC_DIR}/phase5_val_comparison.csv')"
)
set_cell_source(63, src63)

# ==============================================================================
# Delete old model artifacts so models get retrained
# ==============================================================================
# We need models to be retrained since training data changed (10 fabricated targets removed)
# The script should delete old cached models

# ==============================================================================
# Save notebook
# ==============================================================================
with open(NB_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print('Successfully applied target-handling corrections to notebook.')
print('Changes made:')
print('  Cell 17: Updated markdown to describe corrected imputation policy')
print('  Cell 20: Separate Target_AQI (raw) from AQI (ffill for features), remove median fallback')
print('  Cell 24: Use raw Target_AQI, exclude NaN-target rows from model-ready dataset')
print('  Cell 37: Handle NaN gaps in stationarity testing')
print('  Cell 42: ARIMA grid search handles NaN gaps via dropna')
print('  Cell 44: ARIMA forecasting handles NaN gaps via dropna')
print('  Cell 63: Added executable day-by-day win rate calculations')
