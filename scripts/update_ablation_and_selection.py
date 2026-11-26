import json

with open('notebooks/AQI_Forecasting.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

cell_54_new = """# ── Section 22: Sequence Generator & Sequence Length Ablation Study ─────────
def create_sequences(X, y, dates, L):
    X_seq, y_seq, seq_dates = [], [], []
    y_flat = np.asarray(y).ravel()
    for i in range(len(X) - L + 1):
        target = y_flat[i + L - 1]
        if np.isnan(target):
            continue  # Exclude sequence whose target label is unobserved!
        X_seq.append(X[i : i + L])
        y_seq.append(target)
        seq_dates.append(dates[i + L - 1])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32), np.array(seq_dates)

# Define compact PyTorch LSTM model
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

# Ablation study over lookback horizons L in {7, 14, 30}
ablation_preds_by_L = {}
ablation_full_results = []
actual_val_map = dict(zip(pd.to_datetime(df_lstm_val['Date']), df_lstm_val['ARIMA_Resid']))

X_tr_sc = x_scaler.transform(df_lstm_train[FINAL_15_FEATURES].values)
y_tr_sc = np.full(len(df_lstm_train), np.nan)
y_tr_sc[valid_train_resid_mask] = y_scaler.transform(df_lstm_train.loc[valid_train_resid_mask, 'ARIMA_Resid'].values.reshape(-1, 1)).ravel()

X_v_sc = x_scaler.transform(df_lstm_val[FINAL_15_FEATURES].values)
y_v_sc = y_scaler.transform(df_lstm_val['ARIMA_Resid'].values.reshape(-1, 1)).ravel()

for L in [7, 14, 30]:
    torch.manual_seed(42)
    np.random.seed(42)

    X_tr_sq, y_tr_sq, _ = create_sequences(X_tr_sc, y_tr_sc, df_lstm_train['Date'].values, L)
    X_v_sq, y_v_sq, v_dt = create_sequences(X_v_sc, y_v_sc, df_lstm_val['Date'].values, L)

    tr_ds = TensorDataset(torch.from_numpy(X_tr_sq), torch.from_numpy(y_tr_sq).unsqueeze(1))
    val_ds = TensorDataset(torch.from_numpy(X_v_sq), torch.from_numpy(y_v_sq).unsqueeze(1))

    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

    m_l = LSTMResidualModel(input_dim=len(FINAL_15_FEATURES), hidden_dim=32, dropout=0.2)
    opt = torch.optim.Adam(m_l.parameters(), lr=0.005, weight_decay=1e-4)
    crit = nn.HuberLoss(delta=1.0)

    best_vl = float('inf')
    best_w = None
    for ep in range(1, 35):
        m_l.train()
        for bx, by in tr_loader:
            opt.zero_grad()
            crit(m_l(bx), by).backward()
            opt.step()
        m_l.eval()
        v_loss = sum(crit(m_l(bx), by).item() * len(bx) for bx, by in val_loader) / len(X_v_sq)
        if v_loss < best_vl:
            best_vl = v_loss
            best_w = {k: v.clone() for k, v in m_l.state_dict().items()}

    m_l.load_state_dict(best_w)
    m_l.eval()
    with torch.no_grad():
        preds_unscaled = y_scaler.inverse_transform(m_l(torch.from_numpy(X_v_sq)).numpy()).ravel()

    v_dt_pd = pd.to_datetime(v_dt)
    ablation_preds_by_L[L] = pd.DataFrame({'Date': v_dt_pd, 'Pred': preds_unscaled})

    # Date-aligned full validation metrics for this L
    actual_aligned = np.array([actual_val_map[d] for d in v_dt_pd])
    mae_l = mean_absolute_error(actual_aligned, preds_unscaled)
    rmse_l = np.sqrt(mean_squared_error(actual_aligned, preds_unscaled))
    r2_l = r2_score(actual_aligned, preds_unscaled)
    ablation_full_results.append({
        'L': L, 'MAE': round(mae_l, 3), 'RMSE': round(rmse_l, 3), 'R2': round(r2_l, 4), 'N': len(X_v_sq)
    })

# Strict common-date intersection across L in {7, 14, 30}
common_ablation_dates = sorted(
    set(ablation_preds_by_L[7]['Date'])
    .intersection(set(ablation_preds_by_L[14]['Date']))
    .intersection(set(ablation_preds_by_L[30]['Date']))
)
actual_common = np.array([actual_val_map[d] for d in common_ablation_dates])

ablation_common_results = []
for L in [7, 14, 30]:
    preds_common = ablation_preds_by_L[L].set_index('Date').loc[common_ablation_dates, 'Pred'].values
    mae_c = mean_absolute_error(actual_common, preds_common)
    rmse_c = np.sqrt(mean_squared_error(actual_common, preds_common))
    r2_c = r2_score(actual_common, preds_common)
    ablation_common_results.append({
        'L': L, 'MAE': round(mae_c, 3), 'RMSE': round(rmse_c, 3), 'R2': round(r2_c, 4), 'N': len(common_ablation_dates)
    })

# Programmatic selection: minimum validation RMSE on the strict common-date intersection
best_ablation = min(ablation_common_results, key=lambda r: r['RMSE'])
L_SELECTED = best_ablation['L']

print('=' * 90)
print('SEQUENCE LENGTH ABLATION STUDY — FULL PER-L VALIDATION (DATE-ALIGNED)')
print('=' * 90)
for res in ablation_full_results:
    print(f"L = {res['L']:2d} | Val RMSE = {res['RMSE']:6.3f} | Val MAE = {res['MAE']:6.3f} | R² = {res['R2']:.4f} (N = {res['N']})")

print()
print('=' * 90)
print(f'COMMON-DATE ABLATION INTERSECTION (N = {len(common_ablation_dates)}: {common_ablation_dates[0].date()} to {common_ablation_dates[-1].date()})')
print('=' * 90)
for res in ablation_common_results:
    marker = '  <-- SELECTED (Lowest Val RMSE)' if res['L'] == L_SELECTED else ''
    print(f"L = {res['L']:2d} | Val RMSE = {res['RMSE']:6.3f} | Val MAE = {res['MAE']:6.3f} | R² = {res['R2']:.4f} (N = {res['N']}){marker}")
print('=' * 90)
print(f'Selected Sequence Length (Primary Criterion = Validation RMSE): L_SELECTED = {L_SELECTED}')
"""

nb['cells'][54]['source'] = [line + '\n' for line in cell_54_new.strip().split('\n')]

# Update Cell 56: remove hardcoded L_SELECTED = 14 so it uses L_SELECTED from Cell 54
cell_56_src = ''.join(nb['cells'][56]['source'])
cell_56_src = cell_56_src.replace(
    '# ── Section 23: Train Final Regularized LSTM Residual Model (L = 14) ────────\nL_SELECTED = 14',
    '# ── Section 23: Train Final Regularized LSTM Residual Model ─────────────────\nprint(f"Using validation-selected sequence length: L_SELECTED = {L_SELECTED}")'
)
nb['cells'][56]['source'] = [line + '\n' for line in cell_56_src.strip().split('\n')]

with open('notebooks/AQI_Forecasting.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print('Updated Cells 54 and 56 successfully!')
