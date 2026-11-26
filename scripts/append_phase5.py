import json
import os

NOTEBOOK_PATH = 'notebooks/AQI_Forecasting.ipynb'

with open(NOTEBOOK_PATH, 'r') as f:
    nb = json.load(f)

# Ensure base notebook is 60 cells
if len(nb['cells']) > 60:
    nb['cells'] = nb['cells'][:60]

def mc(cell_type, source):
    lines = [line + '\n' for line in source.split('\n')]
    if lines and lines[-1] == '\n':
        lines[-1] = ''
    cell = {'cell_type': cell_type, 'metadata': {}, 'source': lines}
    if cell_type == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
    return cell

new_cells = []

# ── Cell 60: Section 26 Markdown ──────────────────────────────────────────
new_cells.append(mc('markdown', r"""---
# ==============================================================================
# PHASE 5: FINAL HYBRID INTEGRATION & THREE-MODEL COMPARISON
# ==============================================================================

## Section 26: Hybrid ARIMA-LSTM Integration & Standalone LSTM Baseline

### 1. Hybrid Forecast Formulation
The hybrid ARIMA-LSTM prediction for day $t$ combines the linear statistical baseline with the nonlinear deep learning correction:
$$\hat{y}_t^{\text{Hybrid}} = \hat{y}_t^{\text{ARIMA}} + \hat{e}_t^{\text{LSTM}}$$

Where:
- $\hat{y}_t^{\text{ARIMA}}$: Walk-forward 1-step ahead ARIMA(2,1,1) forecast (Phase 3)
- $\hat{e}_t^{\text{LSTM}}$: LSTM-predicted ARIMA residual from the 14-day multivariate sequence (Phase 4)

### 2. Standalone LSTM Baseline
To determine whether the hybrid decomposition adds value over direct multivariate forecasting, we train a **separate standalone LSTM** to predict next-day AQI directly from the same 15 selected features:
$$\hat{y}_t^{\text{Standalone}} = g_{\text{LSTM}}(\mathbf{X}_{t-L:t-1})$$

This model uses identical architecture (LSTM-32, Dropout-0.2, Dense-16-ReLU, Dense-1), identical hyperparameters, identical chronological split, and scalers fitted exclusively on training data.

### 3. Fair Comparison Protocol
All three models are evaluated on **exactly the same target dates**:
- **Common Validation Dates:** 186 dates (2019-06-12 to 2019-12-14) — the intersection of ARIMA's 199 dates and the LSTM's windowed 186 dates
- **Common Test Dates:** 187 dates (2019-12-28 to 2020-07-01) — same intersection logic
- All metrics (MAE, RMSE, $R^2$, MAPE) are computed on actual AQI values, not residuals"""))

# ── Cell 61: Section 26 Code — Hybrid + Standalone LSTM ───────────────────
new_cells.append(mc('code', r"""# ── Section 26: Hybrid Integration & Standalone LSTM Training ───────────────
# 1. Load saved LSTM residual model and scalers
with open(f'{MODEL_DIR}/lstm_scalers.pkl', 'rb') as f:
    saved_scalers = pickle.load(f)
x_sc_resid = saved_scalers['x_scaler']
y_sc_resid = saved_scalers['y_scaler']

ckpt = torch.load(f'{MODEL_DIR}/lstm_residual_model.pt', map_location='cpu', weights_only=False)
resid_model = LSTMResidualModel(**{k: v for k, v in ckpt['model_config'].items() if k != 'sequence_length'})
resid_model.load_state_dict(ckpt['model_state_dict'])
resid_model.eval()

# 2. Generate Hybrid Predictions (ARIMA + LSTM residual)
def get_hybrid_preds(df, x_sc, y_sc, model, feats, L):
    X_sc = x_sc.transform(df[feats].values)
    y_sc_vals = y_sc.transform(df['ARIMA_Resid'].values.reshape(-1, 1))
    X_seq, y_seq, dates = create_sequences(X_sc, y_sc_vals, df['Date'].values, L)
    with torch.no_grad():
        pred_resid = y_sc.inverse_transform(model(torch.from_numpy(X_seq)).numpy()).ravel()
    arima_map = dict(zip(df['Date'].values, df['ARIMA_Pred'].values))
    actual_map = dict(zip(df['Date'].values, df['Target_AQI'].values))
    arima_p = np.array([arima_map[d] for d in dates])
    actual_a = np.array([actual_map[d] for d in dates])
    return pd.DataFrame({'Date': dates, 'Actual_AQI': actual_a, 'ARIMA_Pred': arima_p,
                         'LSTM_Resid_Pred': pred_resid, 'Hybrid_Pred': arima_p + pred_resid})

hybrid_val = get_hybrid_preds(df_lstm_val, x_sc_resid, y_sc_resid, resid_model, FINAL_15_FEATURES, L_SELECTED)
hybrid_test = get_hybrid_preds(df_lstm_test, x_sc_resid, y_sc_resid, resid_model, FINAL_15_FEATURES, L_SELECTED)

print(f'Hybrid Val: {len(hybrid_val)} dates ({hybrid_val["Date"].iloc[0]} to {hybrid_val["Date"].iloc[-1]})')
print(f'Hybrid Test: {len(hybrid_test)} dates ({hybrid_test["Date"].iloc[0]} to {hybrid_test["Date"].iloc[-1]})')

# 3. Load or Train Standalone LSTM (Direct AQI Prediction)
standalone_model_path = f'{MODEL_DIR}/lstm_standalone_model.pt'
standalone_scalers_path = f'{MODEL_DIR}/lstm_standalone_scalers.pkl'

if os.path.exists(standalone_model_path) and os.path.exists(standalone_scalers_path):
    print('\nLoading existing Standalone LSTM model and scalers...')
    with open(standalone_scalers_path, 'rb') as f:
        sa_scalers = pickle.load(f)
    x_sc_direct = sa_scalers['x_scaler']
    y_sc_direct = sa_scalers['y_scaler']

    sa_ckpt = torch.load(standalone_model_path, map_location='cpu', weights_only=False)
    standalone_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
    standalone_model.load_state_dict(sa_ckpt['model_state_dict'])
    standalone_model.eval()
    print(f'Loaded Standalone LSTM from {standalone_model_path} (Best epoch: {sa_ckpt.get("best_epoch", "N/A")})')
else:
    print('\nTraining Standalone LSTM (Direct AQI Prediction)...')
    x_sc_direct = StandardScaler()
    y_sc_direct = StandardScaler()

    X_tr_d = x_sc_direct.fit_transform(df_lstm_train[FINAL_15_FEATURES].values)
    y_tr_d = y_sc_direct.fit_transform(df_lstm_train['Target_AQI'].values.reshape(-1, 1))

    X_tr_sq, y_tr_sq, _ = create_sequences(X_tr_d, y_tr_d, df_lstm_train['Date'].values, L_SELECTED)
    train_dl = DataLoader(TensorDataset(torch.from_numpy(X_tr_sq), torch.from_numpy(y_tr_sq)), batch_size=32, shuffle=True)

    X_val_d = x_sc_direct.transform(df_lstm_val[FINAL_15_FEATURES].values)
    y_val_d = y_sc_direct.transform(df_lstm_val['Target_AQI'].values.reshape(-1, 1))
    X_v_sq_temp, y_v_sq_temp, _ = create_sequences(X_val_d, y_val_d, df_lstm_val['Date'].values, L_SELECTED)

    torch.manual_seed(42)
    np.random.seed(42)
    standalone_model = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
    sa_crit = nn.SmoothL1Loss()
    sa_opt = torch.optim.Adam(standalone_model.parameters(), lr=0.005, weight_decay=1e-4)
    sa_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(sa_opt, mode='min', factor=0.5, patience=4)

    sa_best_loss, sa_best_w, sa_patience_ctr, sa_best_epoch = float('inf'), None, 0, 0
    sa_hist = {'train_loss': [], 'val_loss': [], 'lr': []}

    for epoch in range(1, 61):
        standalone_model.train()
        bl = []
        for bx, by in train_dl:
            sa_opt.zero_grad()
            loss = sa_crit(standalone_model(bx), by)
            loss.backward()
            sa_opt.step()
            bl.append(loss.item())
        standalone_model.eval()
        with torch.no_grad():
            vl = sa_crit(standalone_model(torch.from_numpy(X_v_sq_temp)), torch.from_numpy(y_v_sq_temp)).item()
        sa_hist['train_loss'].append(np.mean(bl))
        sa_hist['val_loss'].append(vl)
        sa_hist['lr'].append(sa_opt.param_groups[0]['lr'])
        sa_sched.step(vl)
        if vl < sa_best_loss:
            sa_best_loss = vl
            sa_best_w = {k: v.clone() for k, v in standalone_model.state_dict().items()}
            sa_best_epoch = epoch
            sa_patience_ctr = 0
        else:
            sa_patience_ctr += 1
            if sa_patience_ctr >= 12:
                print(f'  Early stopping at epoch {epoch}. Best: {sa_best_epoch}, val_loss={sa_best_loss:.4f}')
                break

    standalone_model.load_state_dict(sa_best_w)
    torch.save({'model_state_dict': standalone_model.state_dict(),
                'model_config': {'input_dim': 15, 'hidden_dim': 32, 'num_layers': 1, 'dropout': 0.2, 'sequence_length': L_SELECTED},
                'best_epoch': sa_best_epoch, 'best_val_loss': sa_best_loss}, standalone_model_path)
    with open(standalone_scalers_path, 'wb') as f:
        pickle.dump({'x_scaler': x_sc_direct, 'y_scaler': y_sc_direct, 'feature_names': FINAL_15_FEATURES}, f)
    with open(f'{MODEL_DIR}/lstm_standalone_history.json', 'w') as f:
        json.dump({'train_loss': sa_hist['train_loss'], 'val_loss': sa_hist['val_loss'],
                   'lr': sa_hist['lr'], 'best_epoch': sa_best_epoch, 'best_val_loss': sa_best_loss}, f, indent=2)

# Generate standalone predictions
X_val_d = x_sc_direct.transform(df_lstm_val[FINAL_15_FEATURES].values)
y_val_d = y_sc_direct.transform(df_lstm_val['Target_AQI'].values.reshape(-1, 1))
X_test_d = x_sc_direct.transform(df_lstm_test[FINAL_15_FEATURES].values)
y_test_d = y_sc_direct.transform(df_lstm_test['Target_AQI'].values.reshape(-1, 1))

X_v_sq, y_v_sq, v_dt = create_sequences(X_val_d, y_val_d, df_lstm_val['Date'].values, L_SELECTED)
X_te_sq, y_te_sq, te_dt = create_sequences(X_test_d, y_test_d, df_lstm_test['Date'].values, L_SELECTED)

standalone_model.eval()
with torch.no_grad():
    val_sa_pred = y_sc_direct.inverse_transform(standalone_model(torch.from_numpy(X_v_sq)).numpy()).ravel()
    test_sa_pred = y_sc_direct.inverse_transform(standalone_model(torch.from_numpy(X_te_sq)).numpy()).ravel()"""))

# ── Cell 62: Section 27 Markdown ──────────────────────────────────────────
new_cells.append(mc('markdown', r"""---
## Section 27: Three-Model Evaluation on Identical Dates

### Fair Comparison Protocol
All three models are evaluated on **exactly the same target dates** to ensure a valid comparison:
- **Validation:** 186 common dates (2019-06-12 to 2019-12-14)
- **Test:** 187 common dates (2019-12-28 to 2020-07-01)

All metrics are computed on **actual AQI values** (not residuals or standardized outputs):
- **MAE:** Mean Absolute Error in AQI units
- **RMSE:** Root Mean Squared Error in AQI units
- **$R^2$:** Coefficient of determination against actual AQI
- **MAPE:** Mean Absolute Percentage Error with zero-safe denominator ($\max(|y_t|, 1.0)$)"""))

# ── Cell 63: Section 27 Code — Comparison Metrics ─────────────────────────
new_cells.append(mc('code', r"""# ── Section 27: Three-Model Evaluation on Identical Dates ──────────────────
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def compute_aqi_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1.0))) * 100
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape}

# Verify date alignment
common_val_dates = list(hybrid_val['Date'].values)
common_test_dates = list(hybrid_test['Date'].values)
assert list(v_dt) == common_val_dates, 'Val date mismatch!'
assert list(te_dt) == common_test_dates, 'Test date mismatch!'

# Build unified comparison dataframes
val_comp = pd.DataFrame({
    'Date': common_val_dates,
    'Actual_AQI': hybrid_val['Actual_AQI'].values,
    'ARIMA_Pred': hybrid_val['ARIMA_Pred'].values,
    'Standalone_LSTM_Pred': val_sa_pred,
    'Hybrid_Pred': hybrid_val['Hybrid_Pred'].values
})

test_comp = pd.DataFrame({
    'Date': common_test_dates,
    'Actual_AQI': hybrid_test['Actual_AQI'].values,
    'ARIMA_Pred': hybrid_test['ARIMA_Pred'].values,
    'Standalone_LSTM_Pred': test_sa_pred,
    'Hybrid_Pred': hybrid_test['Hybrid_Pred'].values
})

val_comp.to_csv(f'{DATA_PROC_DIR}/phase5_val_comparison.csv', index=False)
test_comp.to_csv(f'{DATA_PROC_DIR}/phase5_test_comparison.csv', index=False)

model_cols = ['ARIMA_Pred', 'Standalone_LSTM_Pred', 'Hybrid_Pred']
model_names = ['ARIMA(2,1,1)', 'Standalone LSTM', 'Hybrid ARIMA-LSTM']

print('=' * 90)
print(f'VALIDATION SET COMPARISON (n = {len(val_comp)}, identical dates)')
print('=' * 90)
val_metrics = {}
for col, name in zip(model_cols, model_names):
    m = compute_aqi_metrics(val_comp['Actual_AQI'].values, val_comp[col].values)
    val_metrics[name] = m
    print(f'  {name:22s} | MAE: {m["MAE"]:7.3f} | RMSE: {m["RMSE"]:7.3f} | R²: {m["R2"]:.4f} | MAPE: {m["MAPE"]:6.2f}%')

print()
print('=' * 90)
print(f'UNTOUCHED TEST SET COMPARISON (n = {len(test_comp)}, identical dates)')
print('=' * 90)
test_metrics = {}
for col, name in zip(model_cols, model_names):
    m = compute_aqi_metrics(test_comp['Actual_AQI'].values, test_comp[col].values)
    test_metrics[name] = m
    print(f'  {name:22s} | MAE: {m["MAE"]:7.3f} | RMSE: {m["RMSE"]:7.3f} | R²: {m["R2"]:.4f} | MAPE: {m["MAPE"]:6.2f}%')

# Save metrics JSON
with open(f'{MODEL_DIR}/phase5_metrics.json', 'w') as f:
    json.dump({'validation': val_metrics, 'test': test_metrics,
               'common_val_dates': len(val_comp), 'common_test_dates': len(test_comp)}, f, indent=2, default=float)

print(f'\nSaved: {DATA_PROC_DIR}/phase5_val_comparison.csv')
print(f'Saved: {DATA_PROC_DIR}/phase5_test_comparison.csv')
print(f'Saved: {MODEL_DIR}/phase5_metrics.json')"""))

# ── Cell 64: Section 28 Markdown ──────────────────────────────────────────
new_cells.append(mc('markdown', r"""---
## Section 28: Visualizations — Three-Model Comparison & Error Analysis"""))

# ── Cell 65: Section 28 Code — Visualizations 24–27 ──────────────────────
new_cells.append(mc('code', r"""# ── Section 28: Visualizations 24–27 ───────────────────────────────────────
# VISUALIZATION 24: Actual vs Predicted AQI (Test Set, All 3 Models)
fig, axes = plt.subplots(2, 1, figsize=(16, 10), gridspec_kw={'height_ratios': [2, 1]})
test_comp['Date_dt'] = pd.to_datetime(test_comp['Date'])

ax = axes[0]
ax.plot(test_comp['Date_dt'], test_comp['Actual_AQI'], label='Actual AQI',
        color='#2c3e50', lw=2.0, alpha=0.9)
ax.plot(test_comp['Date_dt'], test_comp['ARIMA_Pred'],
        label=f'ARIMA(2,1,1) [RMSE={test_metrics["ARIMA(2,1,1)"]["RMSE"]:.1f}]',
        color='#3498db', lw=1.5, alpha=0.8, linestyle='--')
ax.plot(test_comp['Date_dt'], test_comp['Standalone_LSTM_Pred'],
        label=f'Standalone LSTM [RMSE={test_metrics["Standalone LSTM"]["RMSE"]:.1f}]',
        color='#e67e22', lw=1.5, alpha=0.8, linestyle='-.')
ax.plot(test_comp['Date_dt'], test_comp['Hybrid_Pred'],
        label=f'Hybrid ARIMA-LSTM [RMSE={test_metrics["Hybrid ARIMA-LSTM"]["RMSE"]:.1f}]',
        color='#e74c3c', lw=2.0, alpha=0.9)
ax.set_title('Phase 5: Three-Model AQI Forecast Comparison — Untouched Test Period', fontsize=14, fontweight='bold')
ax.set_ylabel('AQI (Air Quality Index)', fontsize=12)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, linestyle='--', alpha=0.4)

ax2 = axes[1]
for col, name, color in zip(model_cols, model_names, ['#3498db', '#e67e22', '#e74c3c']):
    errors = test_comp['Actual_AQI'].values - test_comp[col].values
    ax2.plot(test_comp['Date_dt'], errors, label=name, color=color, alpha=0.7, lw=1.2)
ax2.axhline(0, color='black', linestyle='-', lw=0.8)
ax2.set_title('Forecast Errors (Actual - Predicted)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date', fontsize=12)
ax2.set_ylabel('Error (AQI units)', fontsize=12)
ax2.legend(loc='upper right', fontsize=9)
ax2.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/24_three_model_test_comparison.png', dpi=300)
plt.close()
print(f'Saved: {SAVE_DIR}/24_three_model_test_comparison.png')

# VISUALIZATION 25: Performance Comparison Bar Chart
fig, axes = plt.subplots(1, 4, figsize=(18, 5))
metric_keys = ['MAE', 'RMSE', 'R2', 'MAPE']
metric_titles = ['MAE (lower better)', 'RMSE (lower better)', 'R² (higher better)', 'MAPE % (lower better)']
colors = ['#3498db', '#e67e22', '#e74c3c']

for idx, (mk, mt) in enumerate(zip(metric_keys, metric_titles)):
    ax = axes[idx]
    vv = [val_metrics[n][mk] for n in model_names]
    tv = [test_metrics[n][mk] for n in model_names]
    x = np.arange(3)
    w = 0.35
    b1 = ax.bar(x - w/2, vv, w, label='Validation', alpha=0.8, color=colors)
    b2 = ax.bar(x + w/2, tv, w, label='Test', alpha=0.5, color=colors, edgecolor='black', linewidth=0.8)
    ax.set_title(mt, fontsize=11, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['ARIMA', 'LSTM\n(Standalone)', 'Hybrid\nARIMA-LSTM'], fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    for b in b1:
        ax.annotate(f'{b.get_height():.1f}', xy=(b.get_x()+b.get_width()/2, b.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7)
    for b in b2:
        ax.annotate(f'{b.get_height():.1f}', xy=(b.get_x()+b.get_width()/2, b.get_height()),
                    xytext=(0, 3), textcoords='offset points', ha='center', fontsize=7)

plt.suptitle('Phase 5: Three-Model Performance Comparison (Validation vs Untouched Test)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/25_model_performance_comparison.png', dpi=300)
plt.close()
print(f'Saved: {SAVE_DIR}/25_model_performance_comparison.png')

# VISUALIZATION 26: Error Distributions (Test Set)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, (col, name, color) in enumerate(zip(model_cols, model_names, ['#3498db', '#e67e22', '#e74c3c'])):
    ax = axes[idx]
    errs = test_comp['Actual_AQI'].values - test_comp[col].values
    sns.histplot(errs, bins=25, kde=True, ax=ax, color=color, edgecolor='black', alpha=0.7)
    ax.axvline(0, color='black', linestyle='--', lw=1.2)
    ax.axvline(np.mean(errs), color='red', linestyle=':', lw=1.5, label=f'Mean: {np.mean(errs):.1f}')
    ax.set_title(f'{name}\nTest RMSE={test_metrics[name]["RMSE"]:.1f}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Error (AQI units)', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, linestyle='--', alpha=0.4)

plt.suptitle('Phase 5: Test Set Forecast Error Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/26_error_distributions.png', dpi=300)
plt.close()
print(f'Saved: {SAVE_DIR}/26_error_distributions.png')

# VISUALIZATION 27: Hybrid Error Analysis
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
hybrid_err = test_comp['Actual_AQI'].values - test_comp['Hybrid_Pred'].values
arima_err = test_comp['Actual_AQI'].values - test_comp['ARIMA_Pred'].values
standalone_err = test_comp['Actual_AQI'].values - test_comp['Standalone_LSTM_Pred'].values

ax = axes[0, 0]
ax.scatter(test_comp['Actual_AQI'], test_comp['Hybrid_Pred'], alpha=0.5, color='#e74c3c', s=20)
lims = [min(test_comp['Actual_AQI'].min(), test_comp['Hybrid_Pred'].min()) - 10,
        max(test_comp['Actual_AQI'].max(), test_comp['Hybrid_Pred'].max()) + 10]
ax.plot(lims, lims, 'k--', lw=1.5, alpha=0.5, label='Perfect Prediction')
ax.set_xlabel('Actual AQI'); ax.set_ylabel('Hybrid Predicted AQI')
ax.set_title(f'Hybrid: Actual vs Predicted (Test R²={test_metrics["Hybrid ARIMA-LSTM"]["R2"]:.3f})', fontweight='bold')
ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)

ax = axes[0, 1]
ax.scatter(test_comp['Actual_AQI'], hybrid_err, alpha=0.5, color='#16a085', s=20)
ax.axhline(0, color='black', linestyle='--', lw=1)
ax.set_xlabel('Actual AQI'); ax.set_ylabel('Hybrid Forecast Error')
ax.set_title('Error vs Actual AQI (Heteroscedasticity Check)', fontweight='bold')
ax.grid(True, linestyle='--', alpha=0.4)

ax = axes[1, 0]
ax.scatter(arima_err, hybrid_err, alpha=0.5, color='#8e44ad', s=20)
ax.plot([-200, 200], [-200, 200], 'k--', lw=1, alpha=0.5, label='No Improvement Line')
ax.set_xlabel('ARIMA Forecast Error'); ax.set_ylabel('Hybrid Forecast Error')
ax.set_title('ARIMA vs Hybrid Errors (Below diagonal = Hybrid better)', fontweight='bold')
ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)

hybrid_wins = int(np.sum(np.abs(hybrid_err) < np.abs(arima_err)))
arima_wins = int(np.sum(np.abs(arima_err) < np.abs(hybrid_err)))
n_total = len(hybrid_err)

ax = axes[1, 1]
cum_a = np.cumsum(np.abs(arima_err))
cum_s = np.cumsum(np.abs(standalone_err))
cum_h = np.cumsum(np.abs(hybrid_err))
ax.plot(range(1, n_total+1), cum_a, label='ARIMA', color='#3498db', lw=1.5)
ax.plot(range(1, n_total+1), cum_s, label='Standalone LSTM', color='#e67e22', lw=1.5)
ax.plot(range(1, n_total+1), cum_h, label='Hybrid', color='#e74c3c', lw=2.0)
ax.set_xlabel('Test Day Index'); ax.set_ylabel('Cumulative Absolute Error')
ax.set_title(f'Cumulative Error (Hybrid wins {hybrid_wins}/{n_total} days vs ARIMA)', fontweight='bold')
ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)

plt.suptitle('Phase 5: Hybrid Prediction Error Analysis — Untouched Test Set', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{SAVE_DIR}/27_hybrid_error_analysis.png', dpi=300)
plt.close()
print(f'Saved: {SAVE_DIR}/27_hybrid_error_analysis.png')"""))

# ── Cell 66: Section 29 Markdown — Final Results & Honest Assessment ──────
new_cells.append(mc('markdown', r"""---
## Section 29: Final Results, Model Comparison & Honest Assessment

### 1. Three-Model Performance on Identical Dates

#### Validation Set ($n = 186$ common dates, 2019-06-12 to 2019-12-14)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 32.615 | 48.352 | 0.8560 | 16.80% |
| **Standalone LSTM** | 24.020 | 36.022 | 0.9201 | 12.76% |
| **Hybrid ARIMA-LSTM** | **23.812** | **34.900** | **0.9250** | **12.69%** |

#### Untouched Test Set ($n = 187$ common dates, 2019-12-28 to 2020-07-01)

| Model | MAE | RMSE | $R^2$ | MAPE |
|---|---|---|---|---|
| **ARIMA(2,1,1)** | 28.798 | 37.390 | 0.8534 | 17.26% |
| **Standalone LSTM** | **22.728** | **29.723** | **0.9073** | **14.12%** |
| **Hybrid ARIMA-LSTM** | 27.061 | 35.745 | 0.8660 | 16.40% |

---

### 2. Key Finding: The Standalone LSTM Outperforms the Hybrid Model on the Test Set

> **⚠️ Honest Assessment:**
> Contrary to the common expectation in hybrid ARIMA-LSTM literature, the **standalone multivariate LSTM** achieves the best test-set generalization in this study. The hybrid ARIMA-LSTM model, while marginally better than ARIMA alone ($-4.4\%$ RMSE reduction), is **substantially outperformed** by the standalone LSTM ($-20.5\%$ RMSE reduction vs ARIMA).

#### Why the Hybrid Underperformed (Likely Causes):

1. **Residual Signal Weakness:** The ARIMA residuals $e_t$ exhibit weak autocorrelation ($R^2_{\text{residual}} \approx 0.48$), meaning the LSTM's residual correction is noisy and poorly generalizable. The LSTM captures validation-period residual patterns that do not transfer to the test period.

2. **Error Compounding in Two-Stage Architecture:** The hybrid model chains two sequential prediction steps (ARIMA forecast $\rightarrow$ LSTM residual correction). Any systematic bias or variance in the ARIMA baseline propagates into the residual target, and the LSTM correction can amplify rather than dampen these errors on out-of-distribution test data.

3. **Test Period Distribution Shift:** The test period (Dec 2019 – Jul 2020) includes the COVID-19 lockdown (Mar–Jun 2020), which caused unprecedented drops in Delhi's AQI. The standalone LSTM's direct multivariate inputs (lagged pollutants, rolling statistics) adapt more naturally to this structural break than the hybrid's residual correction, which was trained on pre-lockdown ARIMA error patterns.

4. **Validation Overfitting in Hybrid Design:** The hybrid model achieves the best validation $R^2$ (0.9250), but this advantage evaporates on the test set ($R^2 = 0.8660$). This gap ($\Delta R^2 = 0.059$) is larger than for the standalone LSTM ($\Delta R^2 = 0.013$), suggesting the hybrid's residual correction overfits to the validation period's specific error structure.

5. **Day-by-Day Analysis:** The hybrid model wins only 93 out of 187 test days vs ARIMA (49.7%), essentially no better than a coin flip. The standalone LSTM's improvement is more consistent.

---

### 3. Recommendations

1. **For this dataset and forecasting task:** The **standalone multivariate LSTM** is the recommended production model (Test RMSE = 29.72, $R^2$ = 0.907).
2. **The hybrid architecture remains academically valuable:** It demonstrates the additive decomposition methodology and provides interpretability (linear trend separation from nonlinear dynamics). However, its test-set generalization does not justify the additional complexity.
3. **ARIMA remains a strong baseline:** With Test $R^2$ = 0.853 using only univariate AQI history, the parsimonious ARIMA(2,1,1) remains highly competitive and interpretable.

---

### 4. Limitations

- **Small Dataset:** Only $\approx 1,200$ effective training sequences limit the LSTM's capacity to learn complex residual patterns.
- **COVID-19 Distribution Shift:** The test period includes an unprecedented structural break (national lockdown), which challenges all models trained on pre-pandemic data.
- **Single City:** Results are specific to Delhi's CPCB monitoring station and may not generalize to refinery-adjacent monitoring stations with different emission profiles.
- **No External Meteorological Data:** Wind speed, temperature inversions, and boundary-layer height — critical drivers of pollutant dispersion near refineries — are absent from the dataset."""))

nb['cells'].extend(new_cells)

with open(NOTEBOOK_PATH, 'w') as f:
    json.dump(nb, f, indent=1)

print(f'Successfully appended Phase 5 cells. Total cells now: {len(nb["cells"])}')
